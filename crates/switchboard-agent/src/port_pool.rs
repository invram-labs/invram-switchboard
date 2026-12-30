//! Managed local worker port allocator strictly bounded to `127.0.0.1:18100..=18199`
//! (`ORD-002`, `REQ-13`).

use std::collections::HashSet;
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use switchboard_core::constants::{MANAGED_WORKER_PORT_MAX, MANAGED_WORKER_PORT_MIN};
use switchboard_core::invram_flags::validate_managed_port;
use switchboard_core::SwitchboardError;

static PROCESS_CLAIMED_PORTS: OnceLock<Mutex<HashSet<u16>>> = OnceLock::new();
static NEXT_PORT_CURSOR: AtomicUsize = AtomicUsize::new(0);

fn process_claimed_ports() -> &'static Mutex<HashSet<u16>> {
    PROCESS_CLAIMED_PORTS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Thread-safe port allocator ensuring managed workers bind strictly within
/// `127.0.0.1:18100..=18199` and never collide with `:8088`, `:8089`,
/// sibling `ManagedPortPool` instances in the same process, or already-bound
/// local sockets.
#[derive(Debug)]
pub struct ManagedPortPool {
    reserved: Mutex<HashSet<u16>>,
    base_offset: usize,
}

impl Default for ManagedPortPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ManagedPortPool {
    /// Create a new empty managed port pool with a well-spaced starting cursor
    /// (`gcd(13, 100) == 1`) across `18100..=18199`.
    #[must_use]
    pub fn new() -> Self {
        let span = usize::from(MANAGED_WORKER_PORT_MAX - MANAGED_WORKER_PORT_MIN) + 1;
        let base_offset = NEXT_PORT_CURSOR.fetch_add(13, Ordering::Relaxed) % span;
        Self {
            reserved: Mutex::new(HashSet::new()),
            base_offset,
        }
    }

    /// Allocate the first available port from this pool's base offset in
    /// `18100..=18199` that is neither currently reserved (locally or
    /// process-wide) nor bound on `127.0.0.1`.
    pub fn allocate(&self) -> Result<u16, SwitchboardError> {
        let span = usize::from(MANAGED_WORKER_PORT_MAX - MANAGED_WORKER_PORT_MIN) + 1;
        let mut global_guard = process_claimed_ports().lock();
        let mut local_guard = self.reserved.lock();

        for step in 0..span {
            let offset = (self.base_offset + step) % span;
            let port = MANAGED_WORKER_PORT_MIN + (offset as u16);
            if local_guard.contains(&port) || global_guard.contains(&port) {
                continue;
            }
            let validated = validate_managed_port(port)?;
            if is_loopback_port_free(validated) {
                global_guard.insert(validated);
                local_guard.insert(validated);
                return Ok(validated);
            }
        }
        Err(SwitchboardError::Conflict(format!(
            "no free managed worker ports available in 127.0.0.1:{MANAGED_WORKER_PORT_MIN}..={MANAGED_WORKER_PORT_MAX}"
        )))
    }

    /// Reserve a specific managed port if it passes `validate_managed_port` and
    /// is currently unreserved (locally and process-wide) and free on `127.0.0.1`.
    pub fn reserve_specific(&self, port: u16) -> Result<u16, SwitchboardError> {
        let validated = validate_managed_port(port)?;
        let mut global_guard = process_claimed_ports().lock();
        let mut local_guard = self.reserved.lock();
        if local_guard.contains(&validated) || global_guard.contains(&validated) {
            return Err(SwitchboardError::Conflict(format!(
                "managed worker port {validated} is already reserved"
            )));
        }
        if !is_loopback_port_free(validated) {
            return Err(SwitchboardError::Conflict(format!(
                "managed worker port {validated} is already bound on 127.0.0.1"
            )));
        }
        global_guard.insert(validated);
        local_guard.insert(validated);
        Ok(validated)
    }

    /// Release a previously allocated port back to the pool.
    pub fn release(&self, port: u16) {
        let mut global_guard = process_claimed_ports().lock();
        let mut local_guard = self.reserved.lock();
        if local_guard.remove(&port) {
            global_guard.remove(&port);
        }
    }

    /// Returns the number of currently reserved managed worker ports.
    #[must_use]
    pub fn reserved_count(&self) -> usize {
        self.reserved.lock().len()
    }
}

impl Drop for ManagedPortPool {
    fn drop(&mut self) {
        let mut global_guard = process_claimed_ports().lock();
        let mut local_guard = self.reserved.lock();
        for port in local_guard.drain() {
            global_guard.remove(&port);
        }
    }
}

fn is_loopback_port_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// RAII lease guard for a managed loopback port in `18100..=18199`.
///
/// Releases the leased port back to [`ManagedPortPool`] at most once via
/// [`PortLease::release`] or on [`Drop`].
#[derive(Debug)]
pub struct PortLease {
    pool: Arc<ManagedPortPool>,
    port: Option<u16>,
}

impl PortLease {
    /// Allocate a managed port from `pool` and bind it to an RAII [`PortLease`].
    pub fn allocate_lease(pool: &Arc<ManagedPortPool>) -> Result<Self, SwitchboardError> {
        let port = pool.allocate()?;
        Ok(Self {
            pool: Arc::clone(pool),
            port: Some(port),
        })
    }

    /// Returns the leased loopback port number, or `0` if already released.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.port.unwrap_or(0)
    }

    /// Explicitly release the leased port back to its pool (idempotent).
    pub fn release(&mut self) {
        if let Some(port) = self.port.take() {
            self.pool.release(port);
        }
    }
}

impl Drop for PortLease {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_pool_allocates_within_range_and_releases_only_the_selected_claim() {
        let pool = ManagedPortPool::new();
        let p1 = pool.allocate().expect("first managed port");
        let p2 = pool.allocate().expect("second managed port");

        assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&p1));
        assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&p2));
        assert_ne!(p1, p2);
        assert_ne!(p1, 8088);
        assert_ne!(p1, 8089);
        assert_eq!(pool.reserved_count(), 2);

        pool.release(p1);
        assert_eq!(pool.reserved_count(), 1);

        // A parallel test can take the OS socket immediately after release.
        // Inspect this allocator's ownership without asking the OS to bind again.
        let owned = pool.reserved.lock();
        assert!(!owned.contains(&p1));
        assert!(owned.contains(&p2));
    }

    #[test]
    fn port_pool_rejects_gateway_agent_and_out_of_range_ports() {
        let pool = ManagedPortPool::new();
        assert!(pool.reserve_specific(8088).is_err());
        assert!(pool.reserve_specific(8089).is_err());
        assert!(pool.reserve_specific(18099).is_err());
        assert!(pool.reserve_specific(18200).is_err());
    }

    #[test]
    fn port_pool_skips_externally_bound_loopback_port() {
        let pool = ManagedPortPool::new();
        // Bind a port near the top of the range so parallel tests starting at
        // MANAGED_WORKER_PORT_MIN do not collide with this socket.
        let mut occupied = None;
        for port in (MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).rev() {
            if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)) {
                occupied = Some((port, listener));
                break;
            }
        }
        let (busy_port, _guard) = occupied.expect("at least one managed port free");
        assert!(pool.reserve_specific(busy_port).is_err());

        let allocated = pool.allocate().expect("allocate skips busy port");
        assert_ne!(allocated, busy_port);
        assert!((MANAGED_WORKER_PORT_MIN..=MANAGED_WORKER_PORT_MAX).contains(&allocated));
    }

    #[test]
    fn parallel_port_pools_never_double_allocate_and_drop_releases_claims() {
        let pool_a = ManagedPortPool::new();
        let pool_b = ManagedPortPool::new();

        let mut seen = HashSet::new();
        for _ in 0..8 {
            let pa = pool_a.allocate().expect("pool_a port");
            let pb = pool_b.allocate().expect("pool_b port");
            assert!(
                seen.insert(pa),
                "pool_a returned duplicate port {pa} already claimed in process"
            );
            assert!(
                seen.insert(pb),
                "pool_b returned duplicate port {pb} already claimed in process"
            );
            assert!(
                pool_b.reserve_specific(pa).is_err(),
                "pool_b must reject port {pa} while claimed by pool_a"
            );
        }

        // Hold a listener across Drop so another allocator cannot legitimately
        // claim the sample between Drop and our inspection of the registry.
        // Rebinding would also test unrelated OS socket activity in parallel tests.
        let (sample_from_a, _listener) = pool_a
            .reserved
            .lock()
            .iter()
            .find_map(|&port| {
                TcpListener::bind(("127.0.0.1", port))
                    .ok()
                    .map(|listener| (port, listener))
            })
            .expect("a pool_a port available to guard");
        assert!(process_claimed_ports().lock().contains(&sample_from_a));
        drop(pool_a);
        let claimed = process_claimed_ports().lock();
        assert!(!claimed.contains(&sample_from_a));
        assert!(pool_b.reserved.lock().is_subset(&claimed));
    }
}
