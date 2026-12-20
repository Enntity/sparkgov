use std::sync::atomic::{AtomicBool, Ordering};

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
const SIGINT: i32 = 2;
#[cfg(unix)]
const SIGTERM: i32 = 15;

#[cfg(unix)]
extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn kill(pid: i32, sig: i32) -> i32;
}

extern "C" fn handle_signal(_sig: i32) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

pub fn install_handlers() {
    STOP_REQUESTED.store(false, Ordering::SeqCst);
    #[cfg(unix)]
    unsafe {
        signal(SIGINT, handle_signal);
        signal(SIGTERM, handle_signal);
    }
}

pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::SeqCst)
}

#[allow(dead_code)]
pub fn request_stop() {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
pub fn pid_is_alive(pid: u32) -> bool {
    unsafe { kill(pid as i32, 0) == 0 }
}

#[cfg(not(unix))]
pub fn pid_is_alive(_pid: u32) -> bool {
    false
}

#[cfg(unix)]
pub fn send_sigterm(pid: u32) -> Result<(), String> {
    let rc = unsafe { kill(pid as i32, SIGTERM) };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("kill({pid}, SIGTERM) failed (rc={rc})"))
    }
}

#[cfg(not(unix))]
pub fn send_sigterm(_pid: u32) -> Result<(), String> {
    Err("send_sigterm requires Unix".into())
}
