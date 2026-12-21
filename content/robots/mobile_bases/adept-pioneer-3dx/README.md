# Pioneer 3-DX

## Physics checklist

- Source assembly 3.7201 kg, corrected to 9 kg, rated payload 17 kg. The source omits drive hub and tyre inertials and assigns unit diagonal moments to light links. Infer drive tyre mass from a solid rubber envelope at 1100 kg/m³ and distribute the remaining mass to the equipped housing. Housing moments use the vendor chassis extents. [Adept datasheet](https://www.ic.unicamp.br/~edson/disciplinas/mc404/2018-2s/abef/labs/lab08/anexos/Pioneer3DX-P3DX-RevA.pdf)
- Restore the two powered hinges that were fixed in the ROS export. Their ground height follows the measured 91.23 mm tyre radius. Retain the rear caster swivel, 26 mm trail and tyre geometry. The top port follows the top plate link. Bolt pattern unverified. [Source description](https://github.com/irsl-sbu/amr-ros-config/tree/3fc4a79/description)
- Maximum speed 1.2 m/s, angular speed 300°/s. Acceleration inferred from the published 25% grade.
