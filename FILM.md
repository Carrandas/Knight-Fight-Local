# The knight fight, part 1: the joust (rendered on this computer)

60 seconds, 30 shots with cuts, 21:9 (1920 x 822), 24 fps. Photoreal film look: a big historical feature film, sunny morning, wet mud. No cartoon, no game look.

## What already exists (read only, never change it there)
- **Story, camera, lens, faces and sound per shot:** `C:/git/previz/scenes/knight-fight/storyboard.md`. Leading.
- **Exact cameras, timing and positions:** `C:/git/previz/scenes/knight-fight/v2/scene.js` with `C:/git/previz/kit.js` (Three.js; read `C:/git/previz/README.md`). The user approved the staging. It leads for story, order, cuts, timing and places. It does NOT lead for movement or for the aim of the lances: do not copy the stiff grey figures, act everything out anew. A camera may become calmer, or change a little where a better movement asks for it.
- **Looks:** `refs/`: sheets of both knights (clean, with bow, covered in mud), princess, king and queen, guard, both horses, weapons, arena, royal box. Exact texts: `C:/git/knight-fight/pictures/prompts/*.txt`. Decisions: `C:/git/knight-fight/README.md`.
- **Compare with:** `refs/ai-version-of-the-last-12-seconds.mp4`, made by an AI video model: good light, mud and natural movement; wrong number of swords, wrong draw. Never use its pictures in the film.
- **Movement recordings:** `input/motion/cmu` (BVH, 120 per second; what is what in `index.txt`): 02_07 to 02_09 sword play, 77_16 to 77_18, 111, 139 and 140 getting up from the ground, 01_07, 01_11 and 01_14 climbing and jumping down. `input/motion/horse`: photo series of a real gallop, canter and rearing with riders; read its `README.md`.
- **Models:** `input/models/README.md` (human bodies and heads) and `input/models/horse/README.md` (**a horse with skeleton, walk, trot, canter and gallop**, saddle and bridle). Read both before building a body.
- Credit in NOTES.md: mocap.cs.cmu.edu; Eadweard Muybridge, 1887.

## Tools
You are free to choose among everything installed: Blender, Three.js, Unreal, Godot, C++, CUDA, Python. Keep what the space battle taught in mind (SKILL.md and team.md of the skill `ai-film-local`): quick looks beat slow perfection; the final picture in one tool, others make things for it; most of the gain comes in the first two rounds, so rebuild boldly there; small CUDA or C++ programs were good helpers; fresh agents instead of old ones with long histories; let two people compete on what matters most, here the galloping horse. One difference: that film had no people or animals, so its ranking of tools need not hold here.

A starting point, not an order:
Blender 5.3 for bodies, armour, skeletons (Rigify has a human and a horse), movement recordings (BVH and FBX import), cloth, hair. Render in Blender (Cycles or EEVEE) or bring everything into Three.js: decide this first, by rendering the same frame of shot 30 both ways and comparing it with `refs`. Paths of all tools: `C:/git/space-battle-challenge/improve/GOAL.md`. Nothing may need an account or a login.
Downloads: no models, textures or sounds. Exceptions: what comes with Blender itself, and whatever the user has put in `input/models` (look there; it may be empty).

## Heads and audience (new, 27 December)
- `src/newheads.py` puts the new heads on the bodies in nine shots (its `PLAN`); `assets/newheads/`. Read its first lines. Expressions work as before, through `T.par` and `src/anim/faces.py`. Grey `--look` pictures keep the old heads, so judge faces only in lit frames (`--one --width 1280`).
- Audience: `assets/crowd_people_4.npz`.
- How they were made: `C:/git/knight-face-test/README.md`, "Version 3". To change a head, work with the scripts there, then copy the new `film_test/<name>_newhead.blend` to `assets/newheads/`. Keep the old file.
- **Memory:** such a shot takes 8 to 11 GB of the 32. `src/cardqueue.py` lets it run alone; do not go round it. Two at once made Windows stop programs. The user's own programs may be open: never close them.
- They are slower: 10 to 17 s per frame at 1920 wide. Render only what changed.

## Order of work: the director decides
The director chooses the order, the method, the team and how much effort each shot gets. Only two things are fixed:
- A complete 60-second film exists after every round. Shots that are not made yet are shown as grey previz, so the user always sees the whole.
- `out/NOTES.md` says honestly which shots are not good enough.

Suggestions, free to ignore:
- Start with a proof: shot 30 (crossed swords, helmets closed) and shot 11 (gallop, lance down). If weight, contact with the ground and the gait are right there, the rest can follow.
- Then the rest of the last clip (26 to 29) and the charges (9, 10, 12, 13, 19 to 24), then 6, 7 and 14.
- Realistic faces are probably very hard and take much time. Shots that depend on one: 1, 3 to 5, 8, 15 to 18, 25, 28. Decide how far to go: later, simpler, or left as previz. The user may let an AI video model make those.
- Better twenty good shots than thirty poor ones.

**Budget:** two Claude sessions tonight: until 02:30, and the one after it. Follow it yourself with `pwsh -NoProfile -File ~/.claude/skills/ai-film-local/scripts/usage.ps1`. The user is happy to see them used: "we're swimming in tokens". You alone decide whether to use agents, how many and which. A fresh reviewer looks at every round; you may start reviewers of your own as well, for example on the movements of one shot. Keep improving as long as it makes the film better: more people, competing versions, a second pass, more shots, a critic. Be ambitious. Only when nothing worthwhile is left, or the proof shows that this way cannot work, write the reason in `out/NOTES.md` and in a file `STOP.txt`; that ends the night.

## Must be right
- The horse gallops like a real horse: footfall, back, neck, weight; hooves throw up mud. The rider moves with it.
- Feet and hooves stand on the ground and do not slide or sink. Hands really hold swords, lances, shields and reins.
- Men in thirty kilos of armour: movements start in the feet and hips, build up, overshoot a little and settle.
- Armour plates are stiff and do not bend like rubber; they slide over each other at the joints.
- White is always on the left, Dark on the right in charges and in the last fight. The bow is on White's right upper arm from shot 3 on.
- White is clean until he falls in shot 24, and muddy afterwards.
- Exactly the right number of swords and lances. Until shot 24 Dark's sword hangs in the scabbard on the right side of his saddle; in shot 26 he rides back in with it already in his hand and the scabbard is empty. He is never seen drawing it. White's belt is empty. After the throw the guard's hand is empty. Three spare lances, then two.
- The thrown sword flies upright and does not spin.
- Helmets with ONE eye slit. Blunt lance tips. Wet mud, never dust.
- Only one castle, at Dark's end. Behind both stands only trees.
- The last picture: blades crossed exactly in the middle, clang, silence.

## Sound
Real-sounding hooves, armour, wood, crowd, as the storyboard says per shot. An orchestral score that follows the story, with the recorded orchestra in `C:/git/space-battle-challenge/tools/orchestra`; no synthesizer music. Music, effects and notes also as separate files.

## Limits
Full render within 7 hours, continuing after a stop. The preview after every round is small and quick: 960 pixels wide, few samples, denoised, 60 seconds of film within 15 minutes; render again only the shots that changed. Judge detail on single full-size frames, not on a full-size film. The full render is made once, automatically, after the last round. The graphics card has 10 GB, one heavy job at a time.
