# The Joust

A one-minute knight film, rendered on one home PC. 30 shots, 1,440 frames, 1920 x 822, 24 fps.

[![Watch The Joust on YouTube](out/thumbnail.png)](https://www.youtube.com/watch?v=4rBNR9SeyA4)

**[▶ Watch the film on YouTube](https://www.youtube.com/watch?v=4rBNR9SeyA4)** (1 minute, with sound)

It is a real 3D film, made in Blender (Cycles), not a clip from an AI video generator. The user directed: story, comments and decisions. Claude (Anthropic), working in Claude Code, wrote the code for the scenes, movement, cameras, light, sound effects and music.

## You cannot render the film with this repository

This is the code only, to read and learn from. The models, heads, hair, motion recordings, reference pictures and orchestra samples are not included, because of their size and because some of them are not ours to share. Paths to folders on the original computer are still in the code and the notes.

## How it works

1. **Movement:** `src/anim/` works out the motion of every person, horse and weapon per shot with Python and numpy, and saves it as one file per shot (`src/tracks.py`).
2. **Picture:** `src/assemble.py` builds each shot in Blender from that motion, with cameras (`src/cams.py`), light and focus (`src/grade.py`), crowd (`src/crowd.py`), cloth (`src/cloth.py`), and mud and splinters (`src/fx.py`).
3. **Models:** `src/build/` makes the arena, armour, clothes, horses' gear and crowd.
4. **Sound:** `audio/effects.py` makes every hoof, hit and breath from the events in the motion. `audio/score.py` holds the score, played with recorded orchestra samples. `audio/mix.py` joins them.
5. **Film:** `tools/film.py` renders and joins everything. `tools/check.py` and `tools/lances.py` check the motion without the graphics card.

`FILM.md` is the description the film was made from. `out/NOTES.md` tells how the rounds went, what was weak, and what changed in the final version.

## What we learned

- Faces and animation are the hardest part. Good still pictures and short sample clips to learn from helped more than anything else.
- Wrists give it away: spread the twist of a hand along the forearm, or the hand seems to come loose from the arm.
- Small movements look more real than big ones.
- AI clips were used as examples for some of the acting. None of them are in the film.

## Credits

- Blender and Human Base Meshes 1.4.1 (CC0), Blender Studio.
- Heads and hair: MetaHuman, Epic Games, reshaped. Not included here.
- Character design and faces: made with Seedream. All characters are fictional.
- Motion recordings: The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. BVH conversion: B. Hahne, cgspeed.com.
- Horse gallop after Eadweard Muybridge, *Animal Locomotion*, 1887, plates 631 and 652.
- Horse base model: https://blendswap.com/blend/28627
- Orchestra: VSCO 2 Community Edition (CC0).

## Licence

The code is under the MIT licence, see `LICENSE`. It does not cover the picture from the film or the material of others named under Credits.
