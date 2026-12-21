# KG-RECON-001 A replay ends at the first success

The replay of a recording stops when the goal is reached, so the release and the retreat of the robot are not checked. Several required checks also stay `unknown` because the recording does not contain the data they need.

**Workaround.** Set `terminate_on_success=false` to replay the complete recording, and read `unknown` as "not checked", not as "passed".
