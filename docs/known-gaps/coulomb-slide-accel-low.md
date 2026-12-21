# KG-PHY-003 Sliding acceleration is 1.3 % too low

A 5 cm box that slides down a slope (friction 0.5, 5° above the friction angle, 5 ms steps) accelerates 1.28 % slower than the Coulomb law predicts. MuJoCo C and MuJoCo-Warp agree with each other. The likely cause is the regularisation of the friction cone.

**Workaround.** None. Allow for this error when you compare sliding motion with the analytic law.
