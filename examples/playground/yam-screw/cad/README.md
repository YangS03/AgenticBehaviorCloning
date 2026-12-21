# Board, seat and screwdriver of yam-screw

![Two YAM arms with an electric screwdriver](../images/rgb.jpg)

Two printable PLA parts and a 1:1 model of the electric screwdriver. All dimensions come from `../params.py`, so the simulated parts are the printed ones.

```
python cad/board_seat.py export            # writes the STEP and STL files
python cad/board_seat.py check             # compares the CAD with the simulation shapes
python cad/board_seat.py render out.png    # assembled, exploded, seat alone
python cad/driver.py                       # writes driver/*.stl and prints the mass estimate
```

Run the commands in `examples/playground/yam-screw`. They need CadQuery.

| File | Part |
|---|---|
| `screw-board.step`, `screw-board.stl` | Board, 200 × 200 × 25 mm, with the seat pocket and the screw tray |
| `screw-seat.step`, `screw-seat.stl` | Seat, 16 × 95 × 8.5 mm, with three countersunk holes |
| `driver/*.stl` | Drawn meshes of the screwdriver and the bit, in metres |

## Board and seat

Frame of the board: origin on the table under the middle hole, x away from the robot, y along the row of holes, z up, in millimetres.

- The holes are at y = −25, 0 and +25, 8 mm from the edge on the robot side. There the fingers can hang in front of the board while they hold a screw.
- The seat lies in an 8.5 mm deep pocket with 0.2 mm clearance (`FIT`). A cut corner lets it drop in one way only. Hold it with tape. To remove it, push it out of the open side.
- The tray is 1.5 mm deep with a floor of 50 × 50 mm. The gripper can pick up a screw anywhere in it.
- The thread is a brass heat-set insert, M3 × 5.7 mm, with an outer diameter of 4.6 mm. If your insert needs another bore than 4.0 mm, change `INSERT_HOLE_D`.
- Tape or clamp the board to the table.

## Printing (0.4 mm nozzle, PLA, no supports)

| Item | Setting |
|---|---|
| Board | Top face up, 0.2 mm layers, 3 walls, 10% infill. About 250 g and 10 to 12 h. Use a brim |
| Seat | Top face on the bed, 0.12 to 0.16 mm layers, 100% infill, elephant-foot compensation 0.15 mm |
| Inserts | Turn the seat upside down and press each insert in at 200 to 220 °C until it stops |
| Fit | If the seat binds, set `FIT` to 0.25; if it rattles, 0.15 |

## Screwdriver

The model is the Xiaomi Mijia electric precision screwdriver MJDDLSD003QW with a PH1 bit. Its frame has the origin at the nose tip and z towards the rear end, with the button on +x.

| Quantity | Value | Source |
|---|---|---|
| Length, diameter, mass | 159 mm, 16.4 mm, 59 g | Manufacturer |
| Bit | 28 mm long, 4.0 mm hex | Manufacturer |
| Sleeve | 7.3 to 43 mm from the tip, 17.0 mm diameter | Measured in product pictures |
| Button pad | 30.9 × 5.2 mm, centre at 63 mm | Measured in product pictures |
| Button travel, switching point | 1.0 mm, 0.6 mm | Estimate |
| Centre of mass | 68 mm from the tip | Estimate from the parts |
| Magnet | 3 N at contact, zero at 2.5 mm | Estimate |

In the simulation, pressing the R half of the pad runs the motor in the direction that drives a screw in. The L half is only drawn. The collision shape is the outside of the real tool; the drawn meshes have no contact and no mass.
