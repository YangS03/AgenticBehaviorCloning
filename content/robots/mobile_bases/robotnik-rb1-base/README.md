# Robotnik RB-1 BASE

## Physics checklist

- Source assembly 27.25 kg, equipped base 30 kg, payload 50 kg. Vendor wheel and housing link masses underrepresent the equipped base. The datasheet includes battery, compute and sensing equipment. Allocate the mass difference to the enclosure and estimate its central inertia using the footprint and height. The corrected housing uses a uniform cylinder. [Manufacturer datasheet](https://robotnik.eu/wp-content/uploads/2024/05/Robotnik_Datasheet_RB-1BASE_2024_EN.pdf)
- Three 51 mm radius passive omniwheels follow the legacy vendor poses. Their normal-only contacts approximate free lateral rolling. [Legacy wheel frames](https://github.com/RobotnikAutomation/rb1_base_common/tree/4b92471/rb1_base_description) Drive wheels retain the 1 kg vendor mass and disc inertia. [Vendor description](https://github.com/RobotnikAutomation/robotnik_description/tree/48b4d3c/urdf)
- The 8% grade gives an inferred 0.782 m/s² traction bound. Speed is capped at 1.55 m/s. The top mounting face follows the chassis skin. Hole pattern unverified.
