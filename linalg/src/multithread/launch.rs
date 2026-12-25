//! How a parallel op is launched on a thread pool.
//!
//! Waking a sleeping thread takes the system longer than many ops last, and a model launches one
//! op after the other. So the thread that launches takes its share of the parts instead of
//! sleeping until they are done, and the threads of the pool stay awake for a short while after
//! each launch, looking for the next one.
//!
//! No more threads than the pool has may be awake. A thread too many shares the core of another,
//! and rayon's own take long to fall asleep there: they yield some thirty times first, and wait
//! for their turn after each. So a thread from outside of the pool is not helped by the pool but
//! by a crew of one thread less, all of which it needs.
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder, Yield};
use tract_data::internal::{TractError, TractResult};

use super::Executor;

tract_data::declare_knob!(
    global TRACT_THREAD_LINGER_US,
    usize,
    500,
    "Microseconds the threads of a pool stay awake after a parallel op, looking for the next one, sparing it their wake-up at the cost of the processor time they spend looking; 0 lets them sleep at once."
);

/// What the launches of one executor share.
#[derive(Default)]
struct PoolState {
    /// The threads that help one from outside of the pool, if they can be spawned.
    crew: OnceLock<Option<ThreadPool>>,
    of_pool: Arc<Awake>,
    of_crew: Arc<Awake>,
}

impl PoolState {
    /// The threads to help the current one with, and which of them are awake.
    fn helpers<'a>(&'a self, pool: &'a ThreadPool) -> (&'a ThreadPool, &'a Arc<Awake>) {
        if pool.current_thread_index().is_none()
            && let Some(crew) = self.crew.get_or_init(|| {
                ThreadPoolBuilder::new()
                    .thread_name(|n| format!("tract-crew-{n}"))
                    .num_threads(pool.current_num_threads() - 1)
                    .build()
                    .ok()
            })
        {
            (crew, &self.of_crew)
        } else {
            (pool, &self.of_pool)
        }
    }
}

/// The threads of a pool that look for a launch.
#[derive(Default)]
struct Awake {
    /// Threads awake between launches, or asked to be.
    lingering: AtomicUsize,
    /// End of the last launch, in microseconds since [`EPOCH`].
    last_launch: AtomicU64,
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
static POOLS: Mutex<Vec<(Weak<ThreadPool>, Arc<PoolState>)>> = Mutex::new(vec![]);

thread_local! {
    /// Whether the thread is running parts, or already lingers. A thread that waits for a nested
    /// launch may be handed any job of the pool: it must not linger on top of that wait.
    static ENGAGED: Cell<bool> = const { Cell::new(false) };
}

struct Engaged(bool);

impl Engaged {
    fn enter() -> Engaged {
        Engaged(ENGAGED.replace(true))
    }
}

impl Drop for Engaged {
    fn drop(&mut self) {
        ENGAGED.set(self.0);
    }
}

fn now_us() -> u64 {
    EPOCH.elapsed().as_micros() as u64
}

/// Waits a little, leaving the processor to any other thread that wants it.
fn pause() {
    for _ in 0..32 {
        std::hint::spin_loop();
    }
    std::thread::yield_now();
}

fn state_of(pool: &Arc<ThreadPool>) -> Arc<PoolState> {
    let mut pools = POOLS.lock().unwrap();
    if let Some((_, state)) = pools.iter().find(|(p, _)| p.as_ptr() == Arc::as_ptr(pool)) {
        return state.clone();
    }
    pools.retain(|(p, _)| p.strong_count() > 0);
    let state = Arc::new(PoolState::default());
    pools.push((Arc::downgrade(pool), state.clone()));
    state
}

/// Runs the jobs of the pool until none was launched for `linger` microseconds.
fn linger_on(state: &Awake, linger: usize) {
    if !ENGAGED.get() {
        let _engaged = Engaged::enter();
        while now_us().saturating_sub(state.last_launch.load(Ordering::Relaxed)) < linger as u64 {
            if rayon::yield_now() != Some(Yield::Executed) {
                pause();
            }
        }
    }
    state.lingering.fetch_sub(1, Ordering::Relaxed);
}

fn keep_awake(pool: &ThreadPool, state: &Arc<Awake>, wanted: usize, linger: usize) {
    state.last_launch.store(now_us(), Ordering::Relaxed);
    while state
        .lingering
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < wanted).then_some(n + 1))
        .is_ok()
    {
        let state = state.clone();
        pool.spawn(move || linger_on(&state, linger));
    }
}

/// The parts of a launch, in one contiguous share for each thread.
///
/// Ops that follow each other cut the same tensors along the same axis, so a thread that keeps its
/// share from one launch to the next finds in its own cache what it wrote there. A thread done
/// with its share helps with the others.
struct Shares {
    count: usize,
    /// For each share, the next part to take in it, and whether a thread has it as its own.
    shares: Vec<Share>,
    stopped: AtomicBool,
}

/// On a cache line of its own, and on the next one too as they are fetched by pairs.
#[repr(align(128))]
struct Share {
    next: AtomicUsize,
    owned: AtomicBool,
}

impl Shares {
    fn new(count: usize, threads: usize) -> Shares {
        let shares = (0..threads).map(|ix| Share {
            next: AtomicUsize::new(ix * count / threads),
            owned: AtomicBool::new(false),
        });
        Shares { count, shares: shares.collect(), stopped: AtomicBool::new(false) }
    }

    /// Runs `f` on the parts of the share of rank `wanted`, or of the next one no thread owns,
    /// then on what is left of the others.
    fn run(&self, wanted: usize, f: &(dyn Fn(usize) -> TractResult<()> + Sync)) -> TractResult<()> {
        let threads = self.shares.len();
        let from = |first: usize| (0..threads).map(move |ix| (first + ix) % threads);
        let own = from(wanted)
            .find(|ix| !self.shares[*ix].owned.swap(true, Ordering::Relaxed))
            .unwrap_or(wanted % threads);
        for share in from(own) {
            let end = (share + 1) * self.count / threads;
            while !self.stopped.load(Ordering::Relaxed) {
                let ix = self.shares[share].next.fetch_add(1, Ordering::Relaxed);
                if ix >= end {
                    break;
                }
                if let Err(e) = f(ix) {
                    self.stopped.store(true, Ordering::Relaxed);
                    return Err(e);
                }
            }
        }
        Ok(())
    }
}

/// Runs `f(0)` to `f(count - 1)` on as many threads as `pool` has, the calling one included, each
/// taking its share of them first: see [`Shares`]. The first error stops the launch.
fn run_on_pool(
    pool: &Arc<ThreadPool>,
    count: usize,
    f: &(dyn Fn(usize) -> TractResult<()> + Sync),
) -> TractResult<()> {
    let threads = pool.current_num_threads().min(count);
    if threads <= 1 {
        return (0..count).try_for_each(f);
    }
    let _engaged = Engaged::enter();
    let shares = Shares::new(count, threads);
    let helping = AtomicUsize::new(threads - 1);
    let failure: Mutex<Option<TractError>> = Mutex::new(None);
    let take_parts = |wanted: usize| {
        if let Err(e) = shares.run(wanted, f) {
            failure.lock().unwrap().get_or_insert(e);
        }
    };
    let linger = TRACT_THREAD_LINGER_US.get();
    let state = state_of(pool);
    let (helpers, awake) = state.helpers(pool);
    helpers.in_place_scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|_| {
                let _engaged = Engaged::enter();
                take_parts(1 + rayon::current_thread_index().unwrap_or(0));
                helping.fetch_sub(1, Ordering::Release);
            });
        }
        take_parts(0);
        // Leaving the scope puts this thread to sleep if a helper is still at work, which is
        // most often about to end.
        let since = Instant::now();
        while helping.load(Ordering::Acquire) > 0
            && since.elapsed() < Duration::from_micros(linger as u64)
        {
            pause();
        }
    });
    if linger > 0 {
        keep_awake(helpers, awake, pool.current_num_threads() - 1, linger);
    }
    failure.into_inner().unwrap().map_or(Ok(()), Err)
}

/// Runs `f(0)` to `f(count - 1)` side by side on `executor`, or in order if it has one thread.
pub(crate) fn run_indexed(
    executor: &Executor,
    count: usize,
    f: impl Fn(usize) -> TractResult<()> + Sync,
) -> TractResult<()> {
    match executor {
        Executor::SingleThread => (0..count).try_for_each(f),
        Executor::MultiThread(pool) => run_on_pool(pool, count, &f),
        Executor::RayonGlobal => (0..count).into_par_iter().try_for_each(&f),
    }
}

/// Runs `f(i, part i)` side by side on `executor` for each of the disjoint `parts`.
pub(crate) fn run_parts<T: Send>(
    executor: &Executor,
    parts: impl Iterator<Item = T>,
    f: impl Fn(usize, T) -> TractResult<()> + Sync,
) -> TractResult<()> {
    let parts: Vec<Mutex<Option<T>>> = parts.map(|p| Mutex::new(Some(p))).collect();
    run_indexed(executor, parts.len(), |ix| {
        let part = parts[ix].lock().unwrap().take();
        part.map_or(Ok(()), |part| f(ix, part))
    })
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use tract_data::internal::bail;

    fn pool(threads: usize) -> Arc<ThreadPool> {
        let Executor::MultiThread(pool) = Executor::multithread(threads) else { panic!() };
        pool
    }

    #[test]
    fn a_thread_takes_its_own_share_first() {
        let shares = Shares::new(8, 4);
        let order = Mutex::new(vec![]);
        let run = |ix: usize| {
            order.lock().unwrap().push(ix);
            Ok(())
        };
        shares.shares[2].owned.store(true, Ordering::Relaxed);
        shares.run(2, &run).unwrap();
        assert_eq!(order.into_inner().unwrap(), [6, 7, 0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn every_index_runs_once() {
        for threads in [1, 2, 4] {
            let executor = Executor::MultiThread(pool(threads));
            for count in [0usize, 1, 2, 3, 4, 7, 64] {
                for _ in 0..50 {
                    let runs: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
                    run_indexed(&executor, count, |ix| {
                        runs[ix].fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    })
                    .unwrap();
                    assert!(runs.iter().all(|r| r.load(Ordering::Relaxed) == 1), "{threads}");
                }
            }
        }
    }

    #[test]
    fn parts_get_their_own_index() {
        let mut data = vec![0usize; 103];
        run_parts(&Executor::MultiThread(pool(4)), data.chunks_mut(10), |ix, part| {
            part.fill(ix + 1);
            Ok(())
        })
        .unwrap();
        assert!(data.iter().enumerate().all(|(i, v)| *v == i / 10 + 1));
    }

    #[test]
    fn an_error_is_returned() {
        let executor = Executor::MultiThread(pool(4));
        for bad in [0usize, 5, 63] {
            let result = run_indexed(&executor, 64, |ix| {
                if ix == bad {
                    bail!("part {ix}")
                }
                Ok(())
            });
            assert_eq!(result.unwrap_err().to_string(), format!("part {bad}"));
        }
    }

    /// Launches made from inside a part, and by several threads at once on one pool, all end.
    #[test]
    fn nested_and_concurrent_launches_end() {
        let pool = pool(3);
        let done = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..100 {
                        run_on_pool(&pool, 5, &|_| {
                            run_on_pool(&pool, 4, &|_| {
                                done.fetch_add(1, Ordering::Relaxed);
                                Ok(())
                            })
                        })
                        .unwrap();
                    }
                });
            }
        });
        assert_eq!(done.load(Ordering::Relaxed), 4 * 100 * 5 * 4);
    }

    /// The threads kept awake go back to sleep, and leave the pool to its other users meanwhile.
    #[test]
    fn lingering_ends() {
        let pool = pool(4);
        let launch = || run_on_pool(&pool, 8, &|_| Ok(())).unwrap();
        launch();
        pool.install(launch);
        let ran = AtomicBool::new(false);
        pool.install(|| ran.store(true, Ordering::Relaxed));
        assert!(ran.load(Ordering::Relaxed));
        let state = state_of(&pool);
        let since = Instant::now();
        for awake in [&state.of_pool, &state.of_crew] {
            while awake.lingering.load(Ordering::Relaxed) > 0 {
                assert!(since.elapsed() < Duration::from_secs(20));
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    /// Launches from inside and from outside of the pool never use more threads than it has.
    #[test]
    fn a_launch_uses_the_threads_of_the_pool_at_most() {
        let pool = pool(3);
        let launch = || {
            let threads = Mutex::new(std::collections::HashSet::new());
            for _ in 0..50 {
                run_on_pool(&pool, 16, &|_| {
                    threads.lock().unwrap().insert(std::thread::current().id());
                    std::thread::sleep(Duration::from_micros(50));
                    Ok(())
                })
                .unwrap();
            }
            threads.into_inner().unwrap().len()
        };
        assert!(launch() <= 3);
        assert!(pool.install(launch) <= 3);
    }
}
