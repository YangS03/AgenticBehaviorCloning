# AgileX Tracer 2.0

## Physics checklist

- The CAD assembly totals 3.580 kg. Its consistent underscale suggests a shell-density export. Mirror the zero-mass rear caster from its mate, then scale to 55 kg, the midpoint of the 54–56 kg rating. The chassis keeps its full scaled COM tensor. The manufacturer rates 150 kg payload. The 100 kg reseller figure conflicts with the model-specific sheet. [AgileX datasheet](https://static.generation-robots.com/media/datasheet-tracer-2-0-agilex-robotics.pdf)
- Fit four swivel and wheel axes to the fixed CAD caster assemblies. Lowest tread vertices give 20 mm of trail. The combined caster visual swivels with the fork. Equal inferred mass split between fork and rolling tread uses the corrected assembly mass after assigning 1% to the compliant carrier. [Vendor model](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/tracer/tracer2_description)
- Two driven 62.5 mm wheels reach a rated 2 m/s at full load. Wheel torque is inferred conservatively from the empty chassis on the 8° rated grade. The mesh gives the two rail centres and deck position.

Vendor chassis CAD. Upward-facing crowns of the two longitudinal mounting extrusions are at 0.170737 m above ground. The central sheet is recessed to 0.1515 m.
