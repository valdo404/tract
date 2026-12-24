//! How a parallel op is launched on a thread pool.
//!
//! Waking a sleeping thread takes the system longer than many ops last, and a model launches one
//! op after the other. So the thread that launches takes its share of the parts instead of
//! sleeping until they are done, and the threads of the pool stay awake for a short while after
//! each launch, looking for the next one.
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use rayon::{ThreadPool, Yield};
use tract_data::internal::{TractError, TractResult};

use super::Executor;

tract_data::declare_knob!(
    global TRACT_THREAD_LINGER_US,
    usize,
    500,
    "Microseconds the threads of a pool stay awake after a parallel op, looking for the next one, sparing it their wake-up at the cost of the processor time they spend looking; 0 lets them sleep at once."
);

/// What the launches on one pool share.
#[derive(Default)]
struct PoolState {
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
fn linger_on(state: &PoolState, linger: usize) {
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

fn keep_awake(pool: &ThreadPool, state: &Arc<PoolState>, linger: usize) {
    state.last_launch.store(now_us(), Ordering::Relaxed);
    let wanted = pool.current_num_threads() - 1;
    while state
        .lingering
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < wanted).then_some(n + 1))
        .is_ok()
    {
        let state = state.clone();
        pool.spawn(move || linger_on(&state, linger));
    }
}

/// Runs `f(0)` to `f(count - 1)` on the calling thread and on all threads of `pool` but one, each
/// taking the next index as it gets free. The first error stops the launch.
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
    let next = AtomicUsize::new(0);
    let helping = AtomicUsize::new(threads - 1);
    let failure: Mutex<Option<TractError>> = Mutex::new(None);
    let take_parts = || {
        loop {
            let ix = next.fetch_add(1, Ordering::Relaxed);
            if ix >= count {
                break;
            }
            if let Err(e) = f(ix) {
                next.store(count, Ordering::Relaxed);
                failure.lock().unwrap().get_or_insert(e);
            }
        }
    };
    let linger = TRACT_THREAD_LINGER_US.get();
    pool.in_place_scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|_| {
                let _engaged = Engaged::enter();
                take_parts();
                helping.fetch_sub(1, Ordering::Release);
            });
        }
        take_parts();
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
        keep_awake(pool, &state_of(pool), linger);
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
        Executor::RayonGlobal => (0..count).into_par_iter().try_for_each(|ix| f(ix)),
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
    use std::sync::atomic::AtomicBool;
    use tract_data::internal::bail;

    fn pool(threads: usize) -> Arc<ThreadPool> {
        let Executor::MultiThread(pool) = Executor::multithread(threads) else { panic!() };
        pool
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
        run_on_pool(&pool, 8, &|_| Ok(())).unwrap();
        let ran = AtomicBool::new(false);
        pool.install(|| ran.store(true, Ordering::Relaxed));
        assert!(ran.load(Ordering::Relaxed));
        let state = state_of(&pool);
        let since = Instant::now();
        while state.lingering.load(Ordering::Relaxed) > 0 {
            assert!(since.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
