//! Test-only native executable for the updater's real version probe.
fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("invram-run 0.3.0-qa-verified");
    } else {
        std::process::exit(2);
    }
}
