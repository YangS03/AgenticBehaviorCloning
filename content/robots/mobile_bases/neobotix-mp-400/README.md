# Neobotix MP-400

## Physics checklist

- Vendor base and running gear 84.447 kg, corrected to 70 kg with 100 kg payload. The wheel macro repeats a 12.7 kg inertial on every small castor. Estimate 0.3 kg per castor from its measured envelope and allocate the rest to the housing after the two drive wheels. Estimate the housing inertia from its corrected mass and CAD bounds. [Platform manual](https://www.neobotix-robots.com/fileadmin/images/downloads/Bedienungsanleitung_2022/MP-400_Englisch.pdf)
- Two 150 mm driven wheels. The nominal caster contact centres follow the lowest tyre vertices. Normal-only contacts admit free lateral rolling. [Vendor geometry](https://github.com/neobotix/neo_simulation2/tree/8320414/robots/mp_400)
- The manual rates 1.5 m/s and 2.4 m/s². The model caps hub velocity at 3.5 rad/s, giving 0.2625 m/s. Deck height and mounting frames follow the manual. Hole pattern unverified.
