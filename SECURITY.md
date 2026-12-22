# Reporting a security issue

Please use [private vulnerability reporting](https://github.com/prathamsingh404/RolloutDelta/security/advisories/new) if it is enabled. Otherwise open an issue requesting a private channel without posting sensitive details. Include the affected revision, platform and smallest safe reproduction once a private channel is available.

Run the CLI in a disposable environment. Keep simulator models, checkpoint trees and reduction journals under your control. File hashes detect changes but do not authenticate a download. Avoid sharing private trajectories, API credentials or local caches in reports.

The [dependency review](docs/DEPENDENCIES.md) lists known findings and limitations of the study locks. Updated dependencies require repeat checks of trajectory parity, camera preprocessing and model normalization.
