# KG-CLOTH-010 Limits of the net-force cloth coupling

`cloth_coupling: "net_force"` returns only the total force of the cloth to the rigid bodies, one substep late. Fingers do not feel the squeeze of a pinch, and a light free body on a cloth falls through: an 8 g box dropped on a cloth over a 6 cm gap reaches the floor. With NeDO the force is noisier than with VBD.

**Workaround.** Use it for position-controlled arms and grippers that lift or drag cloth, with `vbd_backend: "vbd"`. Do not put light free bodies on cloth.
