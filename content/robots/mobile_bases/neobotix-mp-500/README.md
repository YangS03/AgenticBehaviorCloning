# Neobotix MP-500

## Physics checklist

- Vendor base and running gear 10.471 kg, corrected to 70 kg with 80 kg payload. A 5 kg placeholder housing omits most of the equipped platform. Preserve the running gear mass and allocate the remainder to the housing. Estimate the housing inertia from its corrected mass and CAD bounds. [Platform manual](https://www.neobotix-robots.com/fileadmin/user_upload/MP-500_e.pdf)
- Two 260 mm driven wheels. The nominal caster contact centres follow the lowest tyre vertices. Normal-only contacts admit free lateral rolling. [Vendor geometry](https://github.com/neobotix/neo_simulation2/tree/8320414/robots/mp_500)
- The manual rates 1.5 m/s and 2.4 m/s². The model caps hub velocity at 3.5 rad/s, giving 0.455 m/s. Deck height and mounting frames follow the manual. Hole pattern unverified.
