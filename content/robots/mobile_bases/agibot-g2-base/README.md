# agibot-g2-base

## Physics checklist

- Proportional tare allocation: 96.88524 kg source base / 191.43478 kg source whole robot times 185 kg published operating weight. Apply the same factor to each retained tensor. No measured bare-base rating. [Whole robot](https://a.storyblok.com/f/298593/x/380ef106f1/agibot_g2_technical_datasheet_rbtx_en.pdf)
- 91.3714 kg inferred carrying capacity. Lower of native upper-body CAD mass and whole robot operating mass less inferred chassis mass; represents demonstrated native load. [CAD](https://github.com/AgibotTech/genie_sim/tree/a3995e925abeffbc5bf68d309a9bdb46af5c1db6/source/data_collection/config/robot_cfg/G2/G2_omnipicker_fixed_dual.urdf)
- 4 steered hubs, radius 0.07 m, drive effort 8.000 Nm. Body caps 1.463 m/s, 4.883 m/s2 and 4.617 rad/s. [Controller](https://www.agibot.com/DOCS/OS/g2-user-manual)
- Mount and sensor zone share the chassis interface. Bolt pattern unverified.
