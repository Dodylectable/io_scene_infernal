# io_scene_infernal
A Blender 4.X+ plugin to import and export models, skeletons, animations, levels and textures from/to various Infernal Engine games developed by Terminal Reality.

# Supported Games
| Game                                  | Version                   | Import | Export |
| ------------------------------------- | ------------------------- | ------ | ------ |
| BloodRayne                            | Terminal Cut (PC, Steam)  | Yes    | Yes    |
| BloodRayne 2                          | Terminal Cut (PC, Steam)  | Yes    | Yes    |
| Aeon Flux                             | Original Xbox             | Yes    | Yes    |
| Ghostbusters: The Video Game          | Remastered (PC, Steam)    | Yes    | Yes¹   |
| Silent Hill: Book of Memories         | PS Vita                   | Yes    | No     |
| The Walking Dead: Survival Instinct   | PC                        | Yes    | Yes¹   |

*1. Not tested in-game yet.*

# File Support
*010 Editor Binary Templates for the file formats can be found [here](https://github.com/Dodylectable/Research/tree/main/010%20Editor/Terminal%20Reality%20Infernal%20Engine%20(PC%20%26%20Xbox)) on my personal repository*
| Asset Type                   | File Type     | Import Support               | Export Support |
| ---------------------------- | ------------- | ---------------------------- | -------------- |
| Skinned Model                | .BFM          | Yes                          | Yes            |
| Static Model (and Collision) | .SMB          | Yes                          | Yes            |
| Level                        | .BST          | Yes                          | No             |
| Level Placements             | .lvl / .lvlb¹ | Yes, with the level          | No             |
| Skeleton                     | .SKB          | Yes                          | Yes            |
| Animation                    | .ANI²         | Yes                          | Yes            |
| Texture                      | .TEX          | Yes                          | Yes            |
| Material                     | .mtb¹         | Yes                          | Yes³           |

*1. Ghostbusters and later.*

*2. BloodRayne keeps its animations inside the .SKB, so they're imported and exported with it.*

*3. Edited or renamed versions of the game's own materials: texture paths, blend mode and parameters. The shaders inside are compiled, so one can't be made from scratch.*

# Features
- **Global**: One importer / exporter per file format with a **Game** dropdown, batch importing, and progress printed in the System Console. *(In case you're curious or troubleshooting)*
- **Models / Levels**: An import option to import the game's original normals or to recalculate them. *(Looks smoother)*
- **Models / Levels**: The ability to assign random colors to materials or not. *(To help with distinguishing submeshes)*
- **Models / Levels**: An import option to find the textures in the game's folder and set up the shader nodes.
- **Models**: Attachment points, collision, locators and part animation are imported and exported.
- **Models**: The ability to switch vertex groups' bone indexes/indices to bone names and vice versa. *(Object menu)*
- **Materials**: The game's material data is kept in **Material Properties**. *(Texture names, blend mode and flags for BloodRayne 1-2 and Aeon Flux; name, texture paths, blend mode and parameters for Ghostbusters and The Walking Dead)*
- **Skeletons / Animations**: Import a single animation or every animation that a skeleton lists, with an optional **Root Motion** option.
- **Skeletons / Animations**: Export edited or new animations and changed skeletons. *(Bones you didn't touch keep the game's own keys)*
- **Textures**: Format, mip levels and flags are set per image in the **Image Editor** sidebar. DirectXTex's texconv is used for exporting compressed textures.

# Installation Instructions
1. Grab the latest release from the Releases page.
2. In Blender, go to Edit > Preferences > Add-ons > Install from Disk and select the downloaded .zip file, then tick the plugin.
3. The importers and exporters are in File > Import / Export > **Terminal Reality's Infernal Engine**.

# Usage Notes
- The games keep their files in .POD archives, extract them first with [Infernal_PODTool.py](https://github.com/Dodylectable/Research/blob/main/Python/Infernal_PODTool.py) and keep the folder structure. *(The plugin finds skeletons, textures and materials through it)*
- For files outside of the game's folder, set the game folders in the plugin's preferences.
- When replacing a skinned model, keep the original part names. *(The game looks parts up by name and stops on a missing one)* Importing the original model first and editing it keeps everything the game needs.
- See the [wiki](https://github.com/Dodylectable/io_scene_infernal/wiki) for the limitations of each game and guides.

# Credits
- Terminal Reality and everyone who worked on these awesome games and their re-releases
- BloodHammer, turfster and sakis720 - *(Initial Research)*
- [Microsoft](https://github.com/microsoft) - *(For making [DirectXTex](https://github.com/microsoft/DirectXTex) used for processing textures)*
