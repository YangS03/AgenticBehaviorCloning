# Special objects

Nineteen small scenes, each with one object that has its own behaviour. In most of them a scripted finger ([pusher.xml](pusher.xml)) operates the object by contact only.

```sh
../venv-ars/bin/python examples/articulated/special-objects/special_objects.py <example> [--device cuda:0] [--no-video]
```

The command copies the example to `$ARS_DATA_ROOT/special-objects/`, plays the key frames in `interaction.json`, saves the samples and renders a close-up video. `expect` in `interaction.json` gives the state ranges that must hold at the end, and `goal` an optional Goal. Radish, broccoli, cucumber and egg have their own scripts; see their pages.

| Example | What it shows |
|---|---|
| [spring-button](spring-button/README.md) | Spring return and press counting |
| [push-push-drawer](push-push-drawer/README.md) | Push to open, push again to latch |
| [clock](clock/README.md) | Driven hands, a 1:12 gear, a start/stop crown |
| [lathe-carriage](lathe-carriage/README.md) | A handwheel moves a carriage; the state gives a caliper reading |
| [screw-drive](screw-drive/README.md) | A self-locking screw: pushing does nothing, turning moves it |
| [detent-tray](detent-tray/README.md) | A tray that slides into the nearest of three positions |
| [ratchet-jack](ratchet-jack/README.md) | Moves one way only until the release lever is pressed |
| [clamp-slide](clamp-slide/README.md) | A clamp lever locks a slide and stays where it is put |
| [rope-shears](rope-shears/README.md) | Two shears cut a rope into three pieces |
| [pen-cap](pen-cap/README.md) | A pen cap that comes off and goes on at set forces |
| [radish-cut](radish-cut/README.md) | A knife slices a radish |
| [broccoli-cut](broccoli-cut/README.md) | A knife cuts florets off a broccoli |
| [cucumber-water](cucumber-water/README.md) | Cucumber pieces dropped into a bowl of water |
| [brittle-egg](brittle-egg/README.md) | An empty egg shell breaks on impact |
| [snap-lid-tube](snap-lid-tube/README.md) | A 1.5 mL tube with a snap lid at real size |
| [fridge-door](fridge-door/README.md) | A magnetic door seal with a closing spring |
| [desk-lamp](desk-lamp/README.md) | A button switches a lamp; material and light follow |
| [fries](fries/README.md) | Fries change colour with cooking time |
| [key-display](key-display/README.md) | Keys write characters on a screen |

Nyx and OVRTX both draw the `look` changes of a behaviour. Search the capability tree (`content/capabilities`) for how to declare each mechanism.
