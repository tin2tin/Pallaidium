<h1 align="center">PALLAIDIUM</h1>

<p align="center">A free generative AI movie studio integrated into the Blender Video Editor.</p>

<p align="center">
    <a href="https://discord.gg/HMYpnPzbTm"><img src="https://img.shields.io/badge/Chat%20with%20us%20on%20Discord--blue?style=social&logo=discord" alt="Chat with us" title="Chat with us"></a>
    <a href="https://twitter.com/tintwotin"><img src="https://img.shields.io/twitter/follow/tintwotin" alt="Follow us on X" title="Follow us on X"></a>
    <img src="https://img.shields.io/badge/Blender-5.2%2B-orange" alt="Blender 5.2+">
    <img src="https://img.shields.io/badge/Free-Open%20Source-brightgreen" alt="Free & Open Source">
<p>

<hr>

You only truly understand how your film should have been made once it is finished.

Pallaidium turns that insight into a workflow. Prototype the full production cycle with AI before committing to a single frame of real footage. Start from song lyrics or a scene description, convert it to a screenplay with shots, break it down into timed strips, generate the images, animate them, add voices and music, and edit based on the emotional weight of what you see and hear. Then reverse the process — extract captions from the result, reconstruct the screenplay, refine it, and go shoot your real film with the confidence of someone who has already made it.

All of this happens in one place: Blender's Video Sequence Editor. Free and open source.

<video src="https://github.com/user-attachments/assets/81d30bc1-01f6-4b52-8ce7-abf53d53e854" width="50%" controls></video>

## Contents
- [Generation Matrix](#generation-matrix)
- [Features](#features)
- [Requirements](#requirements)
- [How to install](#how-to-install)
- [Usage](#usage)
- [Batch Processing](#batch-processing)
- [Tips](#tips)
- [Useful add-ons](#useful-add-ons)
- [Credits](#credits)

<hr>

## Generation Matrix
This matrix provides a quick overview of the core generative capabilities, mapping input types to possible outputs.

| Input | Image | Video | Text | Audio | Music | Speech |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Text** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Image**| ✅ | ✅ | ✅ | ✅ | | |
| **Video**| ✅ | ✅ | ✅ | ✅ | | |

## Features

|                                                    |                                                     |                                                     |
|----------------------------------------------------|-----------------------------------------------------|-----------------------------------------------------|
| Text to video                                      | Text to image                                       | Text to text                                        |
| Text to speech                                     | Text to audio                                       | Text to music                                       |
| Image to image                                     | Image to video                                      | Image to text                                       |
| Video to video                                     | Video to Image                                      | Video to text                                       |
| ControlNet                                         | OpenPose                                            | Canny                                               |
| ADetailer                                          | IP Adapter Face                                     | IP Adapter Style                                    |
| Multiple LoRAs                                     | LoRA Weight                                         | Style selector                                      |
| Seed                                               | Quality steps                                       | Strip power                                         |
| Frames (Duration)                                  | Word power                                          | Model card selector                                 |
| Batch conversion                                   | Batch refinement of images.                         | Prompt batching                                     |
| Batch upscale & refinement of movies.              | Render-to-path selector.                            | Render finished notification.                       |
| Render Queue (async batch jobs)                    | Job status tracking (PENDING / RUNNING / COMPLETED) | Start / Stop / Cancel controls                      |
| User-defined file path for generated files.        | Seed and prompt added to strip name.                | One-click install and uninstall dependencies.       |

## Requirements
* [Windows](https://github.com/tin2tin/Pallaidium/wiki/Windows-Model-Status). Limited support for [Linux](https://github.com/tin2tin/Pallaidium/issues/105).
* Blender 5.2 or later
* A CUDA-supported Nvidia card with at least 6-16 GB VRAM.
* CUDA: 12.8
* 20+ GB HDD. (Each model is 6+ GB).

For Linux, we'll have to rely on contributor support. Post your issues here: https://github.com/tin2tin/Pallaidium/issues/105

## How to install

**Video walkthrough:** https://www.youtube.com/watch?v=jmSZlEV_ZLw

* First, download and install git (must be on PATH): https://git-scm.com/downloads

* Download Blender 5.2 or later: https://www.blender.org/download/ and unzip it into the Documents folder (avoid paths with spaces or special characters on Windows).  

* Download the add-on: [https://github.com/tin2tin/Pallaidium/archive/refs/heads/main.zip](https://github.com/tin2tin/Pallaidium/archive/refs/heads/main.zip)

* Install the add-on as usual: Preferences > Add-ons > Install > select file > enable the add-on. 

* In the Generative AI add-on preferences, hit the "Install Dependencies" button.

* Restart the computer after installing dependencies, then open Blender normally.

* Open the add-on UI in the Sequencer > Sidebar > Generative AI.

* 5-30 GB must be downloaded first the first time any model is executed.

* When you have Pallaidium installed, reach out on Discord: https://discord.gg/HMYpnPzbTm or leave a note on how it is working for you. It means the world to me to know someone is using it! 

If any Python modules are missing, use this add-on to install them manually:     |
:------------- |
https://github.com/tin2tin/blender_pip      |
If "WARNING: Failed to find MSVC", install "Tools for Visual Studio":
https://aka.ms/vs/17/release/vs_BuildTools.exe
If error: "Missing DLL", install Microsoft Visual C++ Redistributable:
https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170


## Uninstall

Python dependencies are now installed into the Blender user data folder, separate from the Blender executable:

- **Windows:** `%APPDATA%\Blender Foundation\Blender\5.2\datafiles\Pallaidium\site-packages`
- **Linux:** `~/.config/blender/5.2/datafiles/Pallaidium/site-packages`

To remove Pallaidium's Python libraries, delete the `Pallaidium` folder at the path above.

To remove the add-on itself, disable and uninstall it via Preferences > Add-ons, or delete the Blender 5.2 folder from your Documents folder (Windows portable install).

To remove only the downloaded AI model weights, delete the Hugging Face cache folder manually:

- **Linux:** `~/.cache/huggingface/hub`
- **Windows:** `%userprofile%\.cache\huggingface\hub`


## Usage

The addon panel is located in the **Video Sequence Editor > Sidebar (N-Panel) > Generative AI** tab.

### Basic Workflow

1.  **Choose Output:** In the "Output" section of the panel, select whether you want to generate an `Image`, `Video`, `Audio`, or `Text`.
2.  **Select Model:** Based on your output choice, select a specific AI model from the dropdown list.
3.  **Set Input:**
    -   **For Prompts:** Leave the `Input` dropdown on `Prompts`.
    -   **For Strips:** Select one or more strips in the VSE timeline and set the `Input` dropdown to `Strips`.
4.  **Configure:** Enter your text prompts and adjust parameters like resolution, quality steps, and guidance scale.
5.  **Generate:**
    -   If using `Prompts`, click the **`Generate`** button.
    -   If using `Strips`, click the **`Generate from Strips`** button.

The generated media will be saved to the directory specified in the addon preferences and automatically added to your VSE timeline on a new channel.

## Remote Backends (optional)

Pallaidium runs models **locally** by default. Optionally, it can also drive an
external generation server that speaks the **OpenAI-`/v1`-dialect Backend
Contract** — letting you offload generation to a beefier machine or a cloud
provider while the add-on stays a thin client. This is entirely opt-in; nothing
changes unless you enable it.

### Enabling (one-click)

In **Preferences → Add-ons → Pallaidium**, find the **Remote Backend** box:

1. **Model Source** — choose what appears in the model dropdowns:
   - **Local** (default) — only models that run locally in Blender.
   - **Remote** — only models served by the configured backend.
   - **Local & Remote** — both, side by side.
2. **Adapter** — pick a bundled connector:
   - **Mock** — tiny canned media; verifies the wiring with zero setup.
   - **ComfyUI** — forwards to a running ComfyUI (set the **ComfyUI URL** field;
     start ComfyUI first).
   - **fal.ai** — cloud models; paste your key in **Remote Backend Key**.
   - **PixelDojo** — generate or edit images and video with a PixelDojo API key and credits.
   - **Custom URL** — connect to a backend you started yourself (type its URL +
     optional key; falls back to `PALLAIDIUM_BACKEND_URL` / `PALLAIDIUM_BACKEND_KEY`).
3. Click **Start Backend**. Pallaidium launches the connector with Blender's own
   Python (no console, no `pip`), fills in the URL, queries `GET /v1/models`, and
   adds each model to the dropdowns prefixed `[Remote]`. Click **Stop Backend**
   when done. (For **Custom URL** the button is **Connect & Load Models** — there
   is nothing to launch.) **Refresh Models** re-queries the list at any time.

The connector runs only while started; discovered models are cached so they
reappear after a Blender restart. Remote models then behave like any other: pick
one, set your prompt / inputs / standard settings, and Generate. Progress and
**Cancel** work through the queue just like local jobs.

### What works remotely

All four media types are supported — **Movie (video), Image, Audio, and Text
(transcription)** — including reference inputs where the model declares them:

- img2img / img2vid init image, and **multiple** reference images (e.g. Klein, or
  Seedance reference-to-video),
- last-frame / anchor frames for video, motion/structure **control** video,
- **reference audio** and a **Generate Audio** soundtrack toggle for video models
  that declare them (e.g. Seedance 2.0),
- **voice cloning** (reference audio + reference transcript) for TTS,
- IP-Adapter face/style folders.

References are uploaded to the backend via `POST /v1/files`; the exact request
fields are listed in [docs/BACKEND_CONTRACT_EXTENSIONS.md](docs/BACKEND_CONTRACT_EXTENSIONS.md).

### Adding ComfyUI workflows (no console)

With the **ComfyUI** adapter selected, two buttons appear:

- **Import Workflow** — pick a workflow exported from ComfyUI with
  *Settings → enable Dev mode → Save (API Format)*. It's copied into
  `remote_backends/comfyui_workflows/` and becomes a `[Remote] <filename>` model;
  if the backend is running it auto-reloads so the model shows up immediately.
- **Open Folder** — opens that folder to manage workflow files directly.

The adapter detects each workflow's media type and injects your prompt / size /
seed / reference image(s) **by node title** (or via a `<id>.meta.json` sidecar
for complex graphs). Full convention:
`remote_backends/comfyui_workflows/README.md`.

### Other backends

The contract is **provider-agnostic** — any server implementing it works, and you
can switch with the Adapter dropdown. Beyond the bundled connectors:

- **[LocalAI](https://localai.io/)** and other OpenAI-compatible servers — point
  **Custom URL** at them (image/audio via `/v1/images/generations`,
  `/v1/audio/speech`, `/v1/audio/transcriptions`).
- **Your own connector** — drop a stdlib `<name>_adapter.py` + `<name>.manifest.json`
  into `remote_backends/` and it appears in the Adapter dropdown, no add-on
  changes needed. See `remote_backends/README.md` § *Write your own connector*.

The example connectors (mock, ComfyUI, fal.ai, PixelDojo) ship in `remote_backends/`, are
**stdlib-only** (so Pallaidium can launch them with Blender's Python), and are
excluded from the built add-on.

## Change Log

2026-12-18: Add: **Meta Muse Video 2 (fal)** in the fal.ai connector — 720p video with generated sound, 4 to 30 seconds. Press **Stop/Start Backend** and **Refresh Remote Models** to see it.
- Without an input strip it makes text-to-video. With an image or movie strip it makes image-to-video from the strip's first frame.
- **Frames ÷ fps** sets the length in whole seconds, kept within 4 to 30. The output is always 720p.
- **Aspect** (16:9, 9:16, 1:1, 4:3, 3:4, 21:9) replaces X/Y for Muse Video 2 and all Seedance models, and Seedance also gets a **Resolution** choice (480p / 720p, and 1080p for Seedance 2.0 and 1.0). Choosing the model sets X/Y to a size it supports. Seedance now gets the aspect ratio you chose; before, fal picked one.
- Fix: Seedance ran at **480p** when 720p was set, because the queue rounds 720 to 704. The resolution is now taken from the short side, so portrait clips are right too.
- Fix: Seedance gets its length as text, as its fal schema asks, kept within 2 to 12 s for 1.0 and 4 to 15 s for 2.0 Mini.
- The sound comes in as its own strip. The model has no seed and no negative prompt, so those fields are hidden. Remote models can now hide them with `supports_seed` / `supports_negative_prompt`.
- **Estimated cost** shows under Frames for remote models whose connector declares a `pricing` hint, and the estimate is logged when the job is sent. The fal.ai connector now has prices for Muse Video 2 ($0.08/s), all Seedance models (480p or 720p rate, chosen by height) and LTX 2.3 Render-to-Real (per megapixel). Seed Audio and FLUX have no estimate. This is an estimate from fal's list prices; fal bills the actual price.
- Fix: Seedance 2.0 and 2.0 Fast now get a length between 4 and 15 s. Shorter or longer clips were rejected by fal.

2026-12-10: Add: **Recast** for Ideogram 4.6 dev — keep the composition, poses and eye lines of a film still or contact sheet, and replace its actors and location with your own references.
- **Source:** the input strip (one still, or a sheet of several). Stills are found automatically and each one is edited on its own, then reassembled. A Box Editor layout as the prompt sets the stills by hand: one box each.
- **Cast:** turn on **Recast**, pick your images under **Ref.** and give each a **Role**: `man`, `woman: curly red hair, freckles`, `location: white columns, a glass dome, purple ferns`. Describe the location, or the old background tends to stay.
- **Prompt:** one note per still, numbered left to right, top to bottom, with `;` between people: `1: the woman looks left at the man; the man is seen from behind  2: the man looks off-camera to the right  3: keep`. Say where people look and who is seen from behind.
- Eye lines are not always followed; reword that still's note or change the seed. About 40 s per still with SDNQ 8-bit on an RTX 4090.
- **Batch:** select any number of video and image strips and **Add to Queue**: each becomes one still (a video gives its first frame).
- **Lighting:** with a new location, the characters are relit to match it. Describe the light with `light: ...;` in a shot's text or after the location Role: `light: night, violet light from above, purple glow from the ferns;`.
- **Per-shot direction with META strips:** bundle a shot's video with a **text strip** (its note) and, when the camera faces another way, an **image strip** with that view of the location above the video. Describe it in the text: `the man looks right at the woman; background: a white wall with an arched doorway and stairs, purple ferns;`. Select all the METAs and queue them in one go.
- **Memory:** Ideogram 4.6 no longer piles up system RAM on 24 GB cards. VRAM is freed when the queue finishes, and so is RAM after a single job; after a batch Blender still holds some until it is restarted.

2026-12-09: Add: **Ideogram 4.6 dev** — precise image editing and text-to-image in 12 steps. **Run Install Dependencies and restart Blender**: it updates transformers (5.18.0), tokenizers (0.23.3), sdnq (0.3.0) and diffusers.
- **Model:** [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), loaded by default from [OzzyGT's SDNQ 8-bit build](https://huggingface.co/OzzyGT/ideogram_4_6_dev_sdnq_dynamic_8bit) (~19 GB). **Weights** also offers [SDNQ 4-bit](https://huggingface.co/OzzyGT/ideogram_4_6_dev_sdnq_dynamic_4bit) (~12 GB) and the official bf16 (gated, 38 GB).
- **Editing:** the input strip is image 1, the **Ref.** pickers are image 2, 3, …; describe one change ("change the sign to FRESH SUNDAY, keep everything else"). **Output Size of Image 1** keeps the source size, and **Snapback** restores the pixels the edit did not touch.
- **Bounding boxes via the Box Editor:** for text-to-image, boxes place objects and lettering exactly. The model's edit format has no coordinates, so in edits positions are sent as words ("bottom-left", "center").
- **Edit by changing boxes:** extract boxes from an image (Florence-2, or **Active Strip to Box Editor** on a generated image), then move, retype, rewrite, delete or add boxes. Only your changes are sent, and the panel lists them as you work. Export with **Export Ideogram JSON to Strip** and use it as the prompt, with the image as reference. **Track Changes from Here** turns this on for any layout.
- **License:** non-commercial, plus commercial use for companies under US$1M annual revenue. Read it on the model page.
- Tested with SDNQ 8-bit at 1920×1088: ~40–80 s per image on an RTX 4090 after the first download. Ideogram's magic prompt is not included yet.

2026-12-09: Fix: reference images and videos rendered from VSE strips came out darker, because the scene's view transform (AgX/Filmic) was applied to them. Footage is now rendered with the Standard view transform; 3D scene strips keep yours.

2026-12-18: Add: **LoRA support for MiniMax H3 Image and P-H3 Image** via the LoRA panel (folder, files, weight per file). H3 LoRAs in ai-toolkit, musubi-tuner, kohya, DiffSynth and ComfyUI layouts are converted; keys for modules the image model lacks are skipped with a console note, and a LoRA that doesn't fit is skipped without stopping the job. Works with the transformer resident or streamed (~1 s extra load). H3 video LoRAs apply cleanly to MiniMax H3 Image; on P-H3 (a fine-tune) they work but can soften the image, so try a weight of 0.4–0.6. Fix: P-H3 Image works with the latest diffusers, which renamed the pipeline to P-Image-OSS.

2026-11-27: Add: **Kandinsky Super Resolution** (image + video, MIT) and a lighter text encoder for **MiniMax H3 Image**. No new dependencies.
- **Kandinsky Super Resolution (image)** — [Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0), one-step x2/x4 upscaler in 1024 px tiles. Select an image strip and set the target with **Resolution**; **Creativity** (0–8) sets how much detail is invented. Uses [visualbruno's fp8 build](https://huggingface.co/visualbruno/Kandinsky-ImageSR-2.0) (4 GB, ~7.5 GB VRAM peak, runs on 8 GB cards; ~4 s for 720p on an RTX 4090).
- **Kandinsky Super Resolution (video)** — [Kandinsky-6.0-VSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers), 2-step video upscaler. Select a MOVIE strip and set the target with **Resolution**; **Scale** Auto picks x2/x2.25/x4, **Strength** (default 0.7) sets added detail. Up to 361 frames, source audio kept. bf16 (16.6 GB download), ~11 GB VRAM peak.
- **MiniMax H3 Image, MiniMax H3 and Pika H3 Flex: Text Encoder** — optional Qwen3.5-2B (~4 GB VRAM, frees ~11 GB vs. native) or Qwen3.5-9B instead of the native Qwen3-VL-32B, mapped into H3's text space by [Alissonerdx's Plato's Key](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3). Composition stays close to native; lettering and counts are less exact. In MiniMax H3 and Pika, first/last-frame jobs keep the Qwen3.5 encoder (the frame conditions the clip through the VAE; a test clip matched Native almost frame for frame); H3 Image edits also keep it (references through the VAE: night/snow edits and a two-reference composite matched Native, but new text in an edit breaks, so use Native for text edits); jobs with a Ref Strip or Audio Ref switch to Native automatically, and the queue shows a note when that happens. Native remains the default. For video, dialogue and sound cues come through; timed multi-shot prompts follow the cuts.

2026-11-25: Add: **P-H3 Image** — PrunaAI's image fine-tune of MiniMax-H3 ([PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image), MiniMax H3 Community License; Qwen3-VL-4B parts Apache-2.0), loaded from OzzyGT's SDNQ 4-bit build ([OzzyGT/P_H3_Image_sdnq_dynamic_4bit](https://huggingface.co/OzzyGT/P_H3_Image_sdnq_dynamic_4bit), ~28 GB download) via diffusers' Modular `PH3ImageBlocks`. It samples in **8 steps** (fixed; no CFG, no negative prompt). **Prompt only** = text-to-image; **Input strip and/or Ref. pickers** (up to 8 images) = editing, where the first image is edited and the prompt names the images as `<Picture 1>`, `<Picture 2>`, … It works best at **4–8 MP** (e.g. 2720×1536 or 3872×2176) and with full, specific prompts; artifacts in faces and hands get more frequent below that. Unlike MiniMax H3 Image it uses a small Qwen3-VL-4B text encoder: on an RTX 4090 at 2720×1536 the prompt encodes in ~1 s, a text-to-image job takes ~42 s (edit ~63 s) and VRAM peaks at ~11 GB (text encoder and VAE on the GPU, the transformer streamed block by block). The pipeline's own prompt upsampler (bf16 Qwen3.5-9B) is not used: the prompt renders as written. **Crop Refs to Subject** is shared with MiniMax H3 Image. Needs **Install Dependencies** (latest diffusers) and a restart of Blender.

2026-11-25: Update: **MiniMax H3 Image** — now loads OzzyGT's pre-quantized SDNQ 4-bit build ([OzzyGT/minimax_h3_image_sdnq_dynamic_4bit](https://huggingface.co/OzzyGT/minimax_h3_image_sdnq_dynamic_4bit), stock diffusers classes) instead of quantizing WaveCut's pruned checkpoint: no 40 GB bf16 download, no quantize-once step, and later WaveCut revisions no longer break loading. The text encoder is the same file the MiniMax H3 video plugin uses, so it is not downloaded twice. The VAE is now [ostris' decoder fine-tune](https://huggingface.co/ostris/ostris_h3_image_vae) (encoder unchanged): skin and fine detail look natural instead of over-sharpened, and decoding is faster (~0.8 s). Only 4-bit is offered (the 8-bit build doesn't fit 24 GB VRAM / 32 GB RAM), so the **Weights** option is gone; the previously saved `pallaidium_sdnq/MiniMax-H3-Image-Pruned_*` folders and WaveCut downloads can be deleted. **Memory:** after a job the model is now released completely when the queue offloads it (group-offload hooks, CPU weight copies and VAE wrappers are cleared; VRAM and RAM return to the baseline). A known safetensors bug on Windows ([safetensors#693](https://github.com/huggingface/safetensors/issues/693)) can still crash Blender on a second or later H3 Image load in the same session; for long multi-image runs, restart Blender between H3 Image jobs until it is fixed upstream.

2026-11-10: Speed: reference images and video read through a Qwen-VL vision tower are now encoded much faster. With the bundled torch 2.9.1 / cuDNN 9.10 on Windows, the vision tower's bf16 3D-convolution patch embedding took ~14 ms per patch (about 4 minutes for two 1024 px references); it now runs as a single matrix multiply (milliseconds, same result to within bf16 rounding). Applies to MiniMax H3 (image/video-conditioned modes), Pika H3 Flex, Open-H3 Regenerate, MiniMax H3 Image (and its prompt expander), Qwen-Image Edit 2511, Qwen-Image 2.1 Turbo and DMD2 (references), Krea 2 Turbo (references), Bria Fibo 2.0 (edit images), the FLUX.3 Klein prompt upsampler (references) and Marlin Video Captions.

2026-11-10: Add: **MiniMax H3 Image** — MiniMax's image model built on MiniMax-H3 ([MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), MiniMax-H3-Image Community License) via diffusers' Modular `MiniMaxH3ImageBlocks`. It samples in **6 steps** (fixed; no CFG, no negative prompt). The mode follows the inputs: **prompt only** = text-to-image; **Input strip and/or Ref. pickers** (up to 10 images) = reference editing, where the prompt names the images as `<Picture 1>`, `<Picture 2>`, … Long, complete English descriptions work best; an edit prompt says what to keep, then what to change, then describes the result. Any resolution: below **Min Area** (4 MP by default, the released setting) the model generates on a larger canvas of the same aspect ratio and resizes back, so a small image costs as much as a 2048×2048 one; "Requested Size" turns that off. **Prompt Expansion** runs MiniMax's official PE task prompts ([MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE)) on Qwen3-VL-8B-Instruct (SDNQ int8/uint4 on the fly, ~18 GB once), reads the references for edits, and can pick the aspect ratio (**Use Suggested Aspect Ratio**, keeping the set resolution's area). The official 27B NVFP4 PE model needs SGLang and is not used. **Weights:** the transformer is [WaveCut's pruned checkpoint](https://huggingface.co/WaveCut/MiniMax-H3-Image-Pruned) (AdaLN projections replaced by exact tables, images bit-identical to the original), downloaded once in bf16 (~40 GB) and quantized to SDNQ 4-bit (default, ~10 GB, resident on a 24 GB GPU) or 8-bit (~20 GB, needs 64 GB RAM), then saved to `<HF cache>/pallaidium_sdnq` so later loads skip the bf16 read (the bf16 shards can then be deleted from the HF cache). The text encoder is the MiniMax-H3 conditioner from OzzyGT's SDNQ repos (4-bit ~16 GB, 8-bit ~27 GB), the same files the MiniMax H3 video plugin uses. **Crop Refs to Subject** (off by default) crops Ref. images shot on a plain backdrop (studio portraits, character sheets) to the subject; scenes and the Input image are left whole. The model scales every reference to a 1024 px short edge, so a cropped portrait reference costs fewer tokens: a two-character edit runs ~30% faster with more detail on faces and clothing. Weights, Min Area, Crop Refs, the expansion settings, the expanded prompt (shown as Final Prompt), references and seed are stored in the strip metadata and restored by Redo. Needs **Install Dependencies** (latest diffusers) and a restart of Blender. Note the license's Applicable Territory excludes the EU, UK, South Korea and the USA.

2026-11-09: Add: **Open-H3 Regenerate IC (video upscale to 1080p)** — NVIDIA's in-context refiner for MiniMax-H3 ([Efficient-Large-Model/Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC), MiniMax H3 Community License). It re-renders an existing clip at a higher resolution with added detail while keeping its layout, motion and lettering. Select a MOVIE strip as the input (any video works; MiniMax H3 / Pika H3 Flex output at 1344×768 suits it best); the prompt is optional. The output is **1920×1080** (Resolution height ≥ 800) or 768p (lower heights), 124 frames at 24 fps (about 5.2 s), with the source audio muxed back in. **Steps** chooses the sampler: 3 (fastest), 4, or 8 (HyperFlow, the best quality). It runs on the pruned SDNQ MiniMax-H3 (4-bit with under 64 GB RAM or Low VRAM on, otherwise 8-bit) with the IC, HyperFlow and LMS Sharp LoRAs applied unmerged, plus a vendored 3D latent upscaler (MIT). About 20 min per clip at 1080p on an RTX 4090. 2K needs more than 24 GB VRAM and only runs with the environment variable `PALLAIDIUM_H3IC_ALLOW_2K=1`.

Fix: **MiniMax H3 / Pika H3 Flex** — the Qwen3-VL prompt encoder now runs its attention in chunks and stops at the layer it needs (same output, bit-identical). With long image or video references it peaked at about 23 GB VRAM before and spilled into shared memory; it now stays around 7 GB.

2026-11-08: Add: **ControlFoley** — Xiaomi's controllable video-to-audio (Foley) model ([YJX-Xiaomi/ControlFoley](https://huggingface.co/YJX-Xiaomi/ControlFoley), [code](https://github.com/xiaomi-research/controlfoley)), 44.1 kHz. Pick "Video to Audio: ControlFoley" in the Audio panel; the task follows your inputs: **MOVIE strip + prompt** = sound effects synced to the picture, steered by text (a prompt that contradicts the picture wins: text-controlled V2A); **MOVIE strip + Speaker Ref.** (a 2–4 s sound) = the picture-synced audio takes on the reference's timbre (prompt optional); **MOVIE strip alone** = Foley from the picture; **prompt alone** = text-to-audio. The result is a mono WAV SOUND strip as long as the strip (up to the Duration setting); the model was trained on ~8 s clips. A MOVIE input is rendered through the VSE first, so the sound matches the strip's trimmed range. Runs in bf16: about 13 GB VRAM resident (14 GB peak) and ~9 s for 8 s of audio on an RTX 4090. First use downloads ~17 GB from YJX-Xiaomi/ControlFoley plus MusicGen-Style, DFN5B-CLIP-ViT-H-14-384 and the BigVGAN-v2 vocoder, and fetches the pinned ControlFoley source (not a pip package) into `%LOCALAPPDATA%/Pallaidium/controlfoley`; no Install Dependencies step and nothing added to site-packages. Needs a CUDA GPU. Code is Apache-2.0, but the **weights are CC BY-NC 4.0 (non-commercial)**.

2026-11-01: Add: **Qwen-Image 2.1 DMD2 (2 steps)** — base Qwen-Image 2.1 (SDNQ 8-bit) with the [DMD2 distillation LoRA](https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps) (v1.5), generating in **2 steps** (fixed sigmas `[1.0, 0.5]`, no CFG). Text-to-image or up to 9 reference images ("Picture 1", "Picture 2" in the prompt); extra user LoRAs stack on top. About 18.6 GB download, ~10 GB VRAM peak. Qwen Research License: non-commercial research and evaluation only.

2026-10-29: Add: **Pika H3 Flex** — Pika's six-step post-train of MiniMax-H3 ([Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex), MiniMax H3 Community License). It generates video with a synchronized 32 kHz stereo soundtrack in **6 steps** (fixed; no CFG, no negative prompt). The mode follows the inputs:
- **Text to video + audio:** prompt only.
- **First / last / first+last frame:** the Input image and/or the new **Last Frame** strip picker (an image strip, or a movie strip's first frame). A META strip holding two images at different frame starts also works as first + last.
- **Reference video:** a **Ref Strip** (image or video, shared with MiniMax H3) and/or **Audio Ref.**, with the Input image as an extra image reference. A last frame can't be combined with references and is ignored there.

Prompts are free-form. Describe the shots and camera moves with timings (e.g. `0-3 s: wide shot …`), then add a `Sound:` line for effects, dialogue and music. Video and audio references must run 2–15 s: shorter video references fall back to their first frame as an image reference, shorter audio references are ignored, and longer ones are cut to 15 s. Resolution snaps to Pika's validated 480p / 768p sizes (11 aspect ratios each, e.g. 832×480, 480×832, 1344×768, 768×1344), and length snaps to the model's frame grid at 24 fps: 124–362 frames (5–15 s). Speed on a 24 GB card at 4-bit: about 40–65 s per step at 768×1344 for 5 s; the 480p sizes are roughly 2.5× faster and suit drafts. Pika's own repo ships the base model in bf16 (66 GB per transformer, plus a 66 GB text encoder), so the plugin loads the same OzzyGT SDNQ-pruned MiniMax-H3 weights as MiniMax H3 (4-bit, or 8-bit with ≥ 64 GB RAM; no second download if MiniMax H3 is already cached). Pika's two rank-128 adapters go on top (2 × 2.8 GB, downloaded on first use), plus any user LoRAs. The Ref Strip and Last Frame pickers are saved in the strip metadata and restored by Redo. Needs **Install Dependencies** (latest diffusers, for `PikaH3FlexBlocks`) and a restart of Blender.

2026-10-29: Fix: **Input paths are now saved in the strip metadata.** The queue was dropping the input image, last image, movie, sound, Audio Ref. and Text Ref. paths before writing an output strip's metadata, so Redo couldn't restore them. They are now written for every model, and Redo puts the image, movie, sound, Audio Ref. and Text Ref. paths back into the scene. Note that a restored path stays set for later prompt-only jobs until you clear it.

2026-10-21: Add: **Bria Fibo 2.0** and **Bria Fibo 2.0 Edit Turbo** — Bria's 8B structured-caption model ([ml-resources/Fibo-2.0-dev](https://huggingface.co/ml-resources/Fibo-2.0-dev), 50 steps, guidance 5, negative prompt; [Fibo-2.0-edit-turbo](https://huggingface.co/ml-resources/Fibo-2.0-edit-turbo), 4 steps, no guidance, editing only) via diffusers' `BriaFibo2Pipeline`. The prompt is a plain description or edit instruction, or a JSON caption (`short_description`, `objects`, `text_render`, `edit_instruction`, …). **Editing:** the active input strip plus the Klein-style **Ref.** pickers (up to 4 images in all, addressed as `<image_1>`…`<image_4>` in the prompt); an inpaint mask turns it into a masked edit of one image. **Render Text Images** and **Extra Font** control the small text images the model reads (the repo's Aileron and DejaVu Sans fonts are always used as fallbacks) to spell `text_render` entries. **Weights:** SDNQ 8-bit (default), SDNQ 4-bit or BF16, quantized while loading. LoRAs are attempted through the pipeline. Weights, text-image options, references, mask, negative prompt and seed are stored in the strip metadata and restored by Redo. Weights come from the ungated [ml-resources](https://huggingface.co/ml-resources) mirrors of Bria's originals, so no Hugging Face login is needed; the license is CC BY-NC 4.0 (non-commercial). Needs **Install Dependencies** (latest diffusers) and a restart of Blender.

2026-11-19: Add: **Voice Isolator** — [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator) (Apache-2.0, 64M params, 256 MB download). Select a SOUND strip (for a video, its audio strip) and pick "Voice Isolation: Inworld Voice Isolator" in the Audio panel (no prompt): the strip is split into two 48 kHz SOUND strips, **voice** (noise, music, room tail and quieter voices removed) and **background** (the rest). It is a denoiser, not a speaker selector: voices at similar level are usually both kept. Needs **Install Dependencies** for `inworld-voice-isolation`, then a restart of Blender.

2026-10-18: Add: **SAM-Audio Large** — Meta's [facebook/sam-audio-large](https://huggingface.co/facebook/sam-audio-large) sound-isolation model (SAM License). Select a SOUND strip (for a video, its audio strip), pick "Sound Isolation: SAM-Audio Large" in the Audio panel and describe the sound in the prompt (e.g. `a dog barking`, `female speech`, `piano`): the strip is split into two SOUND strips, **target** (the described sound) and **residual** (everything else), at 48 kHz. Weights load from the ungated mirror [ml-resources/sam-audio-large](https://huggingface.co/ml-resources/sam-audio-large) (14.9 GB download, ~8 GB VRAM resident in bf16, peaking at ~14 GB on a full 30 s chunk) plus T5-base; no Hugging Face login is needed. Long clips are separated in 30 s chunks. Span prompts, visual prompts and reranking are not supported yet. Needs **Install Dependencies** for `sam-audio`, `dacvae`, `perception-models`, `descript-audiotools` and `argbind`, then a restart of Blender.

2026-10-17: Add: **MOSS-Image Base** and **MOSS-Image SFT** — OpenMOSS' 5B single-stream DiT ([Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base), the LoRA training target; [SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), fine-tuned for cleaner text grouping and layout), Apache-2.0. Strong English/Chinese text rendering (put `
` or real line breaks in the prompt to control line breaks), prompts up to 4K tokens, arbitrary aspect ratios from 0.25 to 4 megapixels (1-2 MP recommended; sizes snap to multiples of 16). Defaults follow the official guide: 50 Euler steps, CFG 3 (3-6 for short prompts), shift 5, and **Layer Guidance** "Uncond Skip" on layer 22; "Standard SLG" (scale 3) and "Off" (the most realistic look, but details may collapse) are selectable, as are the skip layers (22, 24 and 26 all help) and the shift. Suggested negative prompt: `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`. Features:
- **Layouts via the Box Editor:** Box Editor JSON and FLUX.3 layout prompts are converted to MOSS-Image's centred-pixel `yxyx` layout JSON for the output size. A layout draft from the official `moss-image-prompt-enhancer` skill (`abs`/`xyxy` with its own width/height) is compiled and rescaled to the output size, and a compiled MOSS layout prompt passes through unchanged. (Experimental upstream.)
- **img2img and inpaint**, which the upstream pipeline lacks: Strip Power sets how much of the source strip to keep (img2img) or the repaint strength (inpaint). Inpaint keeps the pixels outside the (slightly feathered) mask exactly. To add an object, make the mask generous and describe the whole scene with the object in it, not only the object.
- **LoRAs** are fused into the bf16 transformer before quantization, so they work with every weight choice. diffusers/PEFT and kohya formats are read. A LoRA that matches no layer is refused with a clear error.
- **Weights:** downloaded in bf16 and quantized while loading with SDNQ: 8-bit (default; resident on GPUs with 22 GB or more, otherwise component CPU offload), 4-bit (for 16 GB or less), or a bf16 transformer with an 8-bit text encoder. The Qwen3.5-9B text encoder, tokenizer and VAE are identical in both repos and always load from Base: about 27 GB on first use, about 10 GB more for SFT. The panel shows what still has to download.
- Prompt embeddings are reused while the prompt and negative prompt stay the same, so batch runs and seed sweeps skip the text encoder.

2026-11-18: Fix: **MiniMax H3 / Pika H3 Flex** no longer run out of VRAM on long or HD clips on 24 GB cards — the CUDA cache is emptied once before the first denoise step and the transformer feed-forward runs in row chunks (bit-identical output).

2026-11-18: Add: **Robin** — text-to-speech via [FixedSeed/Robin](https://huggingface.co/FixedSeed/Robin) (3.6B, 48 kHz, English and Japanese, ~8–10 GB VRAM, ~9 GB download). **Voice** describes the voice in words ("a clear, confident, natural speaking voice, mid-pitched"); a **Speaker Ref.** clip clones a voice instead (Text Ref. = its transcript); **Re-voice** performs a Speaker Ref. recording (max 45 s) again in the Voice / **Robin LoRA** voice, keeping its timing and delivery — the prompt must then be exactly what the recording says. Inline tags like `[laughs]`, `[sigh]`, `[shouting]` work in the prompt, **Steps** defaults to 64 (Robin's own default is 32; 64 sounded cleaner with less voice doubling), **Guidance** above 1 follows the Voice more closely (try 2–3), and long text is chunked, checked and re-rolled automatically. The model's own `robin` package is read from the HF repo (nothing is pip-installed); it needs s3tokenizer 0.3.0, which is unpacked privately to `%LOCALAPPDATA%/Pallaidium/robin` so the pinned 0.2.0 is untouched. License: Fixed Seed Open License (Apache-based, commercial use limited above a revenue threshold).

2026-10-17: Add: **Plapre 3** — Danish text-to-speech via [syvai/plapre-3](https://huggingface.co/syvai/plapre-3) (335M, 24 kHz, ~2.4 GB VRAM). Pick one of five built-in voices (Tor, Ida, Liv, Ask, Kaj), or set a **Speaker Ref.** clip (first 10 s used; its transcript in **Text Ref.** helps) to clone that voice. Long text is split into sentences, and digits are read as Danish words. **Sentence Pause** (default 0.1 s) sets the gap between sentences, and **Max Pause** (default 0.3 s) shortens the model's long pauses inside a sentence, e.g. at commas. Runs on plain transformers (no vLLM). Needs **Install Dependencies** for `kanade-tokenizer`, `jsonargparse` and `num2words`.

2026-10-15: Add: **FLUX.3 Klein** and **FLUX.3 Klein Base** — Black Forest Labs' [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) (step-distilled, 16 steps, no CFG) and [Klein Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) (50 steps, CFG and negative prompt), via Modular Diffusers. Klein loads OzzyGT's pre-quantized SDNQ weights by default ([8-bit](https://huggingface.co/OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_8bit), ~10 GB, ~15 GB VRAM peak; [4-bit](https://huggingface.co/OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit), ~6 GB). These are **not gated** and work out of the box. The official BFL weights (FP8, BF16, and every Klein Base option) are **gated**: before the first run, log in on the [Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) / [Klein Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) model page with the Hugging Face account whose token Pallaidium uses and accept the FLUX Kommunity License. Otherwise the download is refused. Until a gated model is downloaded, the panel shows whether your account has access, with a button to the license page. Needs the latest diffusers (Flux3 support) and **sdnq 0.2.8** (pin bumped from 0.2.4): run Install Dependencies and restart Blender. Features:
- **Text-to-image** and **up to 10 reference images**: the active input strip plus the 9 Ref. pickers (shared with the FLUX.2 Klein plugins). To name a reference in the prompt, count them in that order from `<ref_image_0>`: with a strip as input it is `<ref_image_0>` and the first Ref. is `<ref_image_1>`, otherwise the first Ref. is `<ref_image_0>`.
- **Bounding-box layout**: draw boxes in the **Box Editor** ("Open Box Editor" in the panel) and use "Export FLUX.3 Layout to Strip". Box Editor/Ideogram JSON prompts are also converted on the fly.
- **Layout edits**: per box, "Set as Source Box" stores where a region sits in a reference image. Move the box to its target, or toggle Remove to delete the region. These become `src_bbox`/`tgt_bbox` edit regions. "Active Strip to Box Editor" (or Text to Box Editor) opens a FLUX.3 layout prompt again for editing.
- **Prompt Upsampling**: optional official [prompt upsampler](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup) (Qwen3.5-9B, SDNQ int8/uint4 on the fly). It turns a short request (any language) plus references and boxes into the full English scene caption, and the boxes you drew stay exactly where they are. The prompt the model actually received is stored in the strip metadata as *Final Prompt*.
- **Weights**:
  - **SDNQ 8-bit** (default), or **SDNQ 4-bit** for GPUs with 12 GB or less.
  - **FP8 (Official)**: fast on RTX 40xx and newer. On RTX 40xx, Pallaidium works around a missing torch kernel; older GPUs convert the weights back to full precision on every step.
  - **BF16 (Official)**: the most reliable with LoRAs.
  - Klein Base has no pre-quantized repo yet, so its SDNQ options quantize the official weights while loading. New SDNQ repos go into `_SDNQ_REPOS` in `models_plugins/image/flux3_klein.py`.
  - Below the VRAM a weight choice needs, components are offloaded to the CPU.
  - Changing Weights reloads the model.
- **User LoRAs**, most reliable on BF16 weights.

All settings go through the queue into the strip metadata, and both Redo from Metadata and Redo Job Settings restore them, together with the reference pickers.

2026-10-15: Fix: Install Dependencies now removes stale `.dist-info` folders left behind by earlier upgrades, which made packages (e.g. sdnq) report an old version after updating. The Hugging Face token field is now only shown for models that need it (FLUX.2 Dev no longer asks for one, as its repos are not gated).

2026-10-15: Add: **Qwen-Image 2.1 Turbo** — fast text-to-image and multi-reference generation via diffusers' `QwenImage21Pipeline`, loaded from the pre-quantized [OzzyGT/Qwen_Image_2_1_Turbo_sdnq_dynamic_8bit](https://huggingface.co/OzzyGT/Qwen_Image_2_1_Turbo_sdnq_dynamic_8bit) (SDNQ int8 with Hadamard rotation; needs sdnq ≥ 0.2.2, pinned at 0.2.4). Distilled to **8 steps**, sampled CFG-free (Guidance 1.0; raise it together with a negative prompt to enable true CFG). The active input strip plus up to **9 reference-image slots** (shared with the FLUX.2 Klein plugins) condition the generation, and user LoRAs are supported. The checkpoint's 8-step sigma schedule is passed explicitly, so it also works with diffusers builds that don't yet read `sample_sigmas` from `model_index.json`.

2026-10-15: Add: **Ming-Image 0.1 Design** — text-to-image for UI mockups, posters and infographics with legible text, via the Modular Diffusers port ([OzzyGT/ming_image_0_1_design_diffusers](https://huggingface.co/OzzyGT/ming_image_0_1_design_diffusers) + `OzzyGT/ming_image_custom_blocks`, `trust_remote_code`). **Transparent (RGBA) output on request:** start the prompt with one of the model's trained openers — e.g. `rgba, 4-channel, transparent background`, `isolated subject, alpha matte, no background` or `cutout png, alpha=0 outside the object` — and the alpha is kept with a cleaned-up cutout; any other prompt gives an opaque RGB image. The 16B MoE text encoder (32 GB in bf16) is quantized on the fly to uint4 and the transformer to int8 with SDNQ, so the whole pipeline stays resident on a 24 GB card (whole-component CPU offload on smaller cards). 12 steps, CFG-free by default (Guidance > 1 enables CFG at double cost); width/height snap to multiples of 16, 2048×2048 recommended.

2026-10-15: Add: **YuE2 (Songs)** — full songs with vocals from a style prompt (genre, voice, instruments, tempo) plus section-tagged lyrics (`[Verse]`, `[Chorus]` …) via [OzzyGT/YuE2-3B-Diffusers](https://huggingface.co/OzzyGT/YuE2-3B-Diffusers) (Modular Diffusers blocks). Plans an ABC score, generates codec tokens, then synthesizes and decodes **48 kHz stereo**; song length follows the lyrics (up to ≈6 min). On Windows, where torch ships without FlashAttention, the plugin patches the CUDA-graph token decoder with a graph-capturable attention: ~90–100 tok/s instead of 12–25 tok/s on an RTX 4090. YuE2 alone uses ~10–12 GB VRAM. Weights are **CC BY-NC 4.0** (non-commercial). Adds `tiktoken` to the requirements.

2026-10-15: Add: **Whistle Transcribe (CPU)** — tiny (17 MB) on-device speech-to-text from [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle), writing subtitles straight into VSE text strips. Runs on the Needle C engine via ctypes — no torch, no GPU — so it never competes with diffusion models for VRAM. English, German, French, Spanish, Italian, Dutch and Polish (auto-detected or chosen), with optional keywords to bias names and terms. Unlike Faster Whisper's proportional timing, subtitles are cut on **word-level timestamps**, so each one starts and ends on the spoken words. Select a SOUND strip, pick "Transcribe: Whistle (CPU)" in the Text panel, and Generate. Adds `cactus-needle==3.2.1` (engine and weights download on first use; telemetry disabled).

2026-10-14: Add: **Fish Audio Drama 3** — multi-speaker dramatic TTS (35B MoE, 80+ languages) with `[sighs]`/`[laughs]` tags and up to 16 cloned voices: the panel's voice list maps entry N (reference clip + transcript, auto-transcribed with Whisper when empty) to `<|speaker:N|>` in the prompt. Runs locally through the native [audio.cpp drama-3-native](https://github.com/JarodMica/audio.cpp/blob/drama-3-native/docs/models/fish_drama3.md) port with [Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) weights: the plugin downloads the GGUF, picks a package/CPU-expert-offload profile from your VRAM, and starts/stops `audiocpp_server` itself (weights unload after 5 idle minutes). audio.cpp must be built once (no prebuilt Drama 3 binaries) — see the docstring in `models_plugins/audio/fish_drama3.py`. `DRAMA3_SERVER_URL` points it at an external audio.cpp/SGLang-Omni server instead.

2026-07-10: Add: **3D output type — Mist / Depth Pass.** A new **3D** output category (alongside Video/Image/Audio/Text) hosts non-AI, scene-manipulating plugins; the first is **Mist / Depth Pass**, which duplicates a selected SCENE strip's scene, rigs an EEVEE Mist compositor pass on the copy (Auto/Custom/Scene-World range, Invert toggle), and drops the result as a new Scene strip one channel above the original — runs on the main thread like the Whisper transcribe plugin, no model download. Also new: **FLUX.2 Klein 9B KV (Consistency)** — multi-reference (up to 9 slots) image generation via the KV-cache pipeline with a consistency LoRA, 4-step distilled checkpoint, separate inpaint fallback to the base 9B architecture; and **LTX-2.3 IC-LoRA Distilled** — a distilled two-stage SDNQ variant of the IC-LoRA control plugin (selectable 4-/8-bit stage weights, 2x/1.5x upscale, audio/guidance-rescale controls), keeping all control-video/audio, 3DREAL, anchor, and lip-sync-audio features of the original.

2026-07-10: Fix: **Reference-image aspect ratio now matches paired photo.** SCENE-strip references fed alongside a photo into multi-reference models (Klein, Qwen, Nano Banana, Veo, Flux, Minimax) were rendered at the outer project scene's own resolution instead of the paired photo's — breaking pixel alignment (e.g. a Mist/Depth-Pass reference losing correspondence with its source photo). `render_strip_to_path()` / `_render_named_strip_image()` now accept a `target_res` override, and the queue passes the job's own output (x, y) through for every reference-strip render.

2026-07-10: Fix: **Klein "Strip Power" slider hidden outside inpaint.** FLUX.2 Klein pipelines (4B, 9B, 9B Schematic, 9B KV) have no strength/denoise parameter for txt2img or multi-reference generation — `image=` is a reference list, not a blend — so the slider was a no-op there and implied lowering it preserves more of the source. New `strip_power_inpaint_only` flag hides it unless an inpaint mask is selected.

2026-07-10: Fix: **LTX-2.3 Multi / IC-LoRA / Extend use the non-distilled base weights** (`OzzyGT/LTX-2.3-sdnq-dynamic-int8`) for the Stage-1 model path, keeping the distilled repo only for the SDNQ config, correcting a mismatch where all three staged plugins loaded the distilled checkpoint as their base.

2026-06-27: Add: **LTX-2.3 3DREAL — video + reference image control.** With Output: Video, the active input strip is rendered to a **trimmed** clip and used as the IC-LoRA `control_video`, while the **Ref Strip** dropdown (now accepts an IMAGE) supplies the frame-0 appearance reference — matching fal/LTX-2.3-3DREAL (`video_url` + `image_url`). The remote **LTX 2.3 Render-to-Real (fal)** model mirrors this: active strip → video, a new **Ref. Image** picker → image. MOVIE input strips are now also re-rendered to their trimmed duration (previously SCENE-only), the temp render shows a per-frame progress bar, and **Control Downscale** now defaults to **2** (≈¼ the control tokens) to cut Stage-1 VRAM.

2026-06-27: Add: **Nano Banana — up to 9 reference images.** The Google Nano Banana (Gemini image) plugin now exposes a **References** count (1–9) that drives how many reference-image picker rows are shown; Nano Banana Pro handles the most. The count and all active reference strips persist to metadata and restore on Redo. Also: the **AI Metadata** panel now shows for TEXT carrier strips that hold `ai_meta_*` props (Screenwriter script-to-screen), and Redo restores LTX-Multi middle-image references.

2026-06-25: Add: **One-click remote backends.** An **Adapter** dropdown (Mock / ComfyUI / fal.ai / Custom URL) plus **Start/Stop Backend** buttons launch a bundled connector with Blender's own Python — no console, no `pip`. Connectors are now **stdlib-only** (`remote_backends/_adapter_http.py` shared helpers), self-describe via `<name>.manifest.json`, and discovered models are cached (`discovery.json`) so they survive a restart. New **fal.ai** connector (queue REST) ships **Seedance 1.0 Pro / Pro Fast**, **Seedance 2.0 / Fast / Mini** (text-, image- and **reference-to-video** with up to 9 reference images), **seed-audio-1.0** TTS, and FLUX dev. Video models can declare `needs_audio_ref` (reference-audio picker) and `supports_audio_output` (**Generate Audio** soundtrack toggle → `generate_audio`). **Import Workflow** / **Open Folder** add ComfyUI workflows from inside Blender. Docs: `remote_backends/README.md`, [docs/BACKEND_CONTRACT_EXTENSIONS.md](docs/BACKEND_CONTRACT_EXTENSIONS.md).

2026-06-24: Add: ComfyUI adapter — explicit node **bindings** for complex workflows. A `<id>.meta.json` `bindings` map names the exact `{node, input}` each request field (prompt/negative/width/height/steps/cfg/fps/num_frames/strength/seed) maps to, so parameters on non-obvious nodes (primitives, LLM prompt-enhance chains, identically-titled encoders) are reached when titling can't disambiguate. Ships a worked **LTX-Video 2.3 22B i2v** workflow (`remote_backends/comfyui_workflows/ltx-2.3-i2v.json`). Also: ComfyUI `/prompt` validation and runtime execution errors now surface their real cause, checkpoint names auto-resolve against the installed list (env override `COMFYUI_CKPT[_<ID>]`), negative seeds wrap to ComfyUI's valid range, and a per-job console log shows the incoming payload and patched node values.

2026-06-24: Add: ComfyUI remote backend adapter (`remote_backends/comfyui_adapter.py`) — drives a local ComfyUI via the contract. Models are added as **API-format workflow files** in `remote_backends/comfyui_workflows/`; media type is auto-detected from the output node and prompt/size/seed/reference image(s) are injected by node title. Built-in SDXL/SD1.5 and LTX-Video templates included. Documented in [docs/BACKEND_CONTRACT_EXTENSIONS.md](docs/BACKEND_CONTRACT_EXTENSIONS.md) § C.

2026-06-24: Add: Remote Backends — optional OpenAI-`/v1`-dialect backend support. New Local / Remote / Local & Remote model source in preferences, Remote Backend URL/Key, and a "Refresh Remote Models" button that discovers a server's models via `GET /v1/models` and lists them (prefixed `[Remote]`) for movie/image/audio/text. Reference inputs (img2img/i2v, multi-ref, voice clone, control) are uploaded via `POST /v1/files`. Provider-agnostic; defaults to Local so existing behavior is unchanged. See [docs/BACKEND_CONTRACT_EXTENSIONS.md](docs/BACKEND_CONTRACT_EXTENSIONS.md).

2026-06-22: Add: Google cloud plugins — Nano Banana (Gemini image: text-to-image, editing, up to 3 reference-image strips) and Veo (video: text/image-to-video, first/last-frame interpolation, Veo 3.1 reference images). Set the API key in add-on preferences. Reference strips persist to metadata and restore on Redo; model-specific controls hide when not applicable.

2026-06-20: Add: Chatterbox Multilingual — text-to-speech and voice cloning in 23 languages via Chatterbox V3. Select a language from the dropdown, optionally provide a speaker reference audio for voice cloning.

2026-06-19: Add: NVIDIA Maxine Super Resolution — AI-powered video and image upscaling via the Maxine VFX SDK. Six quality modes (Ultra, High, Medium, Low, Denoise, Deblur). Requires an NVIDIA GPU with Tensor Cores.

2026-06-19: Fix: LTX-2.3 VAE temporal tiling — fixed `RuntimeError: unflatten` crash in Step 2 / Staged modes caused by odd-sized tiles.

2026-06-15: Add: LTX-2.3 Extend — extend an existing video clip by appending AI-generated continuation frames. Supports audio carry-over via an Audio Strip picker.

2026-06-15: Add: MOSS-TTS — expressive multilingual TTS with zero-shot voice cloning, 31 languages, and inline `[pause Ns]` markers. Two variants: v1.5 (8B, cloning) and VoiceGenerator (1.7B, voice design from text prompt).

<details>
<summary><strong>Older Changes</strong></summary>

2026-06-12: Fix: Ideogram 4 — switched to smaller NF4 weights (~10.5 GB). Added VAE tiling to reduce VRAM spikes.

2026-06-12: Fix: Progress phase display — queue now correctly distinguishes "Downloading model" from "Loading model" status.

2026-06-12: Add: Florence-2 → Mask Editor auto-routing — Box Json results can be sent directly to the Mask Editor.

2026-06-12: Fix: Box Editor and UI panel layout improvements.

2026-06-12: Change: Florence-2 "Ideogram 4" mode renamed to "Box Json".

2026-06-09: Add: Claude agent integration via Blender MCP — call `generate_image()`, `generate_video()`, `generate_audio()`, etc. from Claude agents through the MCP server.

2026-06-09: Fix: Marlin Video Captions — switched to SDNQ int8 quantized weights for stability.

2026-06-09: Add: 20+ new prompt styles — Realism, Motion Still, Character Sheet, Storyboard, and various art/atmosphere/look templates.

2026-06-08: Change: Dependencies now install to the Blender user data directory. Running Blender as Administrator is no longer needed.

2026-06-07: Add: LTX-2.3 N-Anchor mode — place 3+ Image strips in a Meta strip to pin video generation at multiple time points.

2026-06-07: Add: Display System Console preference — toggle console visibility during generation.

2026-06-07: Fix: Local Files Only — now consistently applied across all plugins with a clear error when weights are missing.

2026-06-06: Add: Faster Whisper Transcription — speech-to-text with word-level timestamps into VSE subtitle strips.

2026-06-06: Add: Redo buttons — reload generation settings from any queue job or completed strip's metadata.

2026-06-05: Add: LTX-2.3 First Frame + Last Frame (FLF) mode — anchor first and last frames using two Image strips in a Meta strip.

2026-06-03: Add: FLUX.2 Klein 9B Schematic — generate depth, normal, pose, and segmentation maps from images.

2026-06-03: Add: OmniVoice — multilingual text-to-speech.

2026-06-03: Add: Stem Splitter — separate audio into stems (vocals, drums, bass, etc.).

2026-05-31: Refactor: Plugin architecture — models auto-discovered from `models_plugins/`. Drop a .py file to register a new model.

2026-05-31: Add: Blender 5.2 support.

2026-06-03: Fix: Qwen Image Edit — switched to SDNQ uint4 weights for better quality, fixed reference image rendering and resolution handling.

2026-05-31: Add: Render Queue — async batch generation with per-job status tracking (PENDING / RUNNING / COMPLETED / FAILED). Start / Stop / Cancel controls.

2026-05-31: Add: User-defined render-to path in add-on preferences.

2026-04-10: Add: Qwen3 TTS — voice-cloning text-to-speech with text reference transcript for precise timbre matching. Supports audiobook-length generation.

2026-04-05: Add: ACE Step — AI audio and music generation.

2026-04-01: Add: Hviske Subtitles — automatic subtitle generation via Whisper large-v3-turbo.

2026-03-20: Add: Marlin Video Captions.

2026-02-26: Add: LTX-2 Multi-Input — custom LoRA + detailer LoRA in last step.

2026-02-22: Add: LTX-2 Video as Distilled or Multi-Input (via Meta Strips).

2026-01-23: Add: BFL-FLUX.2 Klein 4B and 9B.

2025-11-28: Add: FLUX.2 & Z-Image & Optimized model-loading.

2025-10-27: Remove 30 dead models.

2025-10-1: Fix: Deps. Add: Qwen Multi-image Edit.

2025-7-05: Add: FLUX Kontext Relight.

2025-6-26: Add: FLUX.1 Dev Kontext. Update Diffusers by installing this: "git+https://github.com/huggingface/diffusers.git" with the Python Module Manager add-on (link below), and restart Blender.

2025-6-22: Add: Long string parsing for Chatterbox (for Audiobooks). Use Blender 5.0 Alpha.

2025-6-14: Add: Chroma txt2vid

2025-6-12: Add: ZuluVision/MoviiGen1.1_Prompt_Rewriter

2025-6-01: Add: Chatterbox with zero shot text to speech and speech to speech voice cloning.

2025_5_29: Add: Flux depth+canny+redux Fix: neg Flux input + py libs

2025-5-12: Add: F5-TTS Voice Cloning

2025-5-09: Update: LTX 0.9.7 w. img, txt & vid input

2025-5-08: FramePack (Img/+Last Img), Img+txt for MMAudio, Flux De-distilled

2025-4-11: Improved LTX 0.95, MetaData, StripPicker, Wan t2i

2025-2-25: Add: MMAudio for Video to Sync Audio

2025-2-21: Support for Skywork/SkyReels-V1-Hunyuan-T2V/I2V. Need a full update of dependencies! (Thx newgenai79 for int4 transformer)

2025-2-15: Add: LoRA support for HunyuanVideo + better preset

2025-2-12: Add multi-media prompting via: OmniGen

2025-2-10:
Update: a-r-r-o-w/LTX-Video-0.9.1-diffusers ZhengPeng7/BiRefNet_HR MiaoshouAI/Florence-2-large-PromptGen-v2.0
New: ostris/Flex.1-alpha Alpha-VLLM/Lumina-Image-2.0 Efficient-Large-Model/Sana_1600M_1024px_diffusers
Fix: Frame by frame (SD XL)
Remove: Corcelio/mobius

2025-1-26: Add: MiniMax Cloud txt/img/subject to video (insert your MiniMax API key in MiniMax_API.txt) and fast FLUX LoRA

2025-1-15: FLUX: faster img2img and inpaint

2024-11-2: Add: Image Background Removal, Stable Diffusion 3.5 Medium, Fast Flux(t2i)

2024-9-19: Add: Image to Video for CogVideoX

2024-9-15: Add: LoRA import for Flux

2024-9-14: Add: Flux Inpaint & Img2img.

2024-9-4: Add: Florence 2 (Image Caption), AudioLDM2-Large, CogVideox-2b, flash_attn on Win.

2024-9-2: Add: Vid2vid for CogVideoX-5b and Parler TTS

2024-8-28: Make CogVideox-5b run on 6 GB VRAM & Flux on 2 GB VRAM

2024-8-27: Add: CogVideoX-5b Remove: Low-quality models

2024-8-5: Add: Flux Dev - NB. needs update of dependencies and 24 GB VRAM

2024-8-2: Add: Flux Schnell - NB. needs update of dependencies and 24 GB VRAM

2024-7-12: Add: Kwai/Kolors (txt2img & img2img)

2024-6-13: Add: SD3 - A "Read" token from HuggingFace must be entered, it's free (img2img). Fix: Installation of Dependencies

2024-6-6: Add: Stable Audio Open, Frame:-1 will inherit duration.

2024-6-1: IP Adapter(When using SDXL): Face (Image or folder), Style (image or folder) New image models: Mobius, OpenVision, Juggernaut X Hyper

2024-4-29: Add: PixArt Sigma 2k, PixArt 1024 and RealViz V4

2024-2-23: Add: Proteus Lightning and Dreamshaper XL Lightning

2024-2-21: Add: SDXL-Lightning 2 Step & Proteus v. 0.3

2024-1-02: Add: WhisperSpeech

2024-01-01: Fix installation and Bark bugs.

2024-01-31: Add OpenDalle, Speed option, SDXL, and LoRA support for Canny and OpenPose, including OpenPose rig images. Prune old models including SD.

2023-12-18: Add: Bark audio enhance, Segmind Vega.

2023-12-1: Add SD Turbo & MusicGen Medium, MPS device for MacOS.

2023-11-30: Add: SVD, SVD-XT, SDXL Turbo

</details>


## Location

<details>

Install Dependencies, and set Sound Notification in the add-on preferences:

![image](https://github.com/tin2tin/Generative_AI/assets/1322593/49ba0182-f8a0-4a1d-b24f-caca9741d033)

Video Sequence Editor > Sidebar > Generative AI:

![image](https://github.com/tin2tin/Pallaidium/assets/1322593/e3c1193d-5e0a-4ed2-acca-3f7a4413e4c1)

## Styles:

![image](https://github.com/user-attachments/assets/44852946-67db-4788-aed0-6e383070c2ac)

See SDXL handling most of the styles here: https://stable-diffusion-art.com/sdxl-styles/

</details>

## Tips:
- If your playback stutters, then select a Movie strip > Menu > Strip > Movie Strip > Set Render Size.
- If you get the message that CUDA is out of memory, restart Blender to free up memory and make it stable again - and try with another model.
- If model **downloads stall or hang** on the large weight files, your network is likely blocking Hugging Face's Xet/CAS transport. Enable **Disable HF Xet/CAS Transport** in the add-on preferences to fall back to plain `huggingface.co` HTTPS. If you are behind a proxy, also set the standard `HTTP_PROXY` / `HTTPS_PROXY` environment variables before launching Blender — `huggingface_hub` honors them automatically, so no further configuration is needed.
- New to Blender? Watch this tutorial: https://youtu.be/4_MIaxzjh5Y?feature=shared

![image](https://github.com/user-attachments/assets/a5c44a7e-c670-49ef-941f-86e521568637)

## Batch Processing

Select multiple strips and hit Generate. 

https://github.com/tin2tin/Pallaidium/assets/1322593/28098eb6-3a93-4bcb-bd6f-53b71faabd8d


## Useful add-ons

<details>

### GPT4BLENDER

Use GPT4ALL to generate image prompts or stories:

https://github.com/tin2tin/GPT4BLENDER

https://github.com/tin2tin/GPT4BLENDER/assets/1322593/ae0d54ae-f904-4eaa-a0c6-e8d0874f8249

### Text to Strip

Convert text from the Text Editor to strips, which can be used as prompts for batch generation.

https://github.com/tin2tin/text_to_strip

![image](https://github.com/user-attachments/assets/f829d338-31ba-45fc-845c-eb563e14ea77)


### Subtitle Editor

Edit, navigate, and i/o text strips.

https://github.com/tin2tin/Subtitle_Editor

![image](https://github.com/user-attachments/assets/6e565c39-b77a-4c13-9726-39fb9f73db58)

### VSE Masking Tools

For creating a mask on top of a clip in the Sequencer, this add-on can be used to input the clip as background in the Blender Image Editor. The created mask can then be added to the VSE as a strip, and converted to video with the above add-on:

https://github.com/tin2tin/vse_masking_tools

![image](https://github.com/tin2tin/Generative_AI/assets/1322593/f2afd36c-34b1-4779-957b-0eb8defed296)

### Add Rendered Strips

Since the Generative AI add-on can only input images or movie strips, you'll need to convert other strip types to movie-strip. For this purpose, this add-on can be used:

https://github.com/tin2tin/Add_Rendered_Strips

![image](https://github.com/tin2tin/Generative_AI/assets/1322593/d8c0a184-d812-440d-a5a8-501a1282d78d)

### Pallaidium Module Checker

Add-on to check if the gen AI models are running error-free in Pallaidium. 

https://github.com/tin2tin/pallaidium_module_checker

<img width="385" height="446" alt="462758956-7dec5ead-c6d0-4846-a1ef-03c3ee47ecd0" src="https://github.com/user-attachments/assets/069dc2ad-9a25-47a1-995a-82e047d872cc" />

### Blender Screenwriter

Write screenplays, add image prompts, and convert everything to times text strips, ready for batch convering to ex. imgage, video or speech.

https://github.com/tin2tin/Blender_Screenwriter

![image](https://github.com/tin2tin/Blender_Screenwriter/blob/master/bsw_tut.gif)

### Low on VRAM?
Disable System memory fallback: https://nvidia.custhelp.com/app/answers/detail/a_id/5490/~/system-memory-fallback-for-stable-diffusion

## Useful Projects

### Trainer for LoRAs: 
https://github.com/Nerogar/OneTrainer

</details>

## Video Examples (Old)

<details>
### Image to Text
https://github.com/tin2tin/Pallaidium/assets/1322593/91eb17e4-72d6-4c69-8e5c-a3d38af5a770


### Scribble
https://github.com/tin2tin/Pallaidium/assets/1322593/c74a4e38-8b16-423b-be78-aadfbfe284dc


### Styles
https://github.com/tin2tin/Pallaidium/assets/1322593/b80812b4-e3be-40b0-a73b-bc55b7eeadf7


### Canny
https://github.com/tin2tin/Pallaidium/assets/1322593/a1e94e09-0147-40ae-b4c2-4ce0671b1289


### OpenPose
https://github.com/tin2tin/Pallaidium/assets/1322593/ac9f278e-9fc9-46fc-a4e7-562ff041964f


### Video to video:
https://github.com/tin2tin/Generative_AI/assets/1322593/c044a0b0-95c2-4b54-af0b-45bc0c670c89


https://github.com/tin2tin/Generative_AI/assets/1322593/0105cd35-b3b2-49cf-91c1-0633dd484177


### Frame by Frame:
https://github.com/tin2tin/Generative_AI/assets/1322593/2dd2d2f1-a1f6-4562-8116-ffce872b79c3
</details>

## Restrictions on using Pallaidium:
- The team behind Pallaidium does not endorse or take responsibility for third-party use.
- The team behind Pallaidium requires verification or explicit permission for redistribution.
- It is prohibited to use Pallaidium to generate content that is demeaning or harmful to people, their environment, culture, religion, etc.
- It is prohibited to use Pallaidium for pornographic, violent, and bloody content generation.
- It is prohibited to use Pallaidium for error and false information generation.
- It is prohibited to use Pallaidium for commercial misuse or misrepresentation.
  
## Restrictions on using the AI models:
- Pallaidium does not include any genAI models(weights). If the user decides to use a model, it is downloaded from HuggingFace. 
- In general, the models can only be used for non-commercial purposes and are meant for research purposes.
- Consult the individual models on HuggingFace to read up on their licenses and ex. if they can be used commercially.

## Credits 

- The [Diffusers](https://github.com/huggingface/diffusers) lib makes the following weights accessible through the Pallaidium UI:

### Video:
- [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2)
- [Lightricks/LTX-2 Multi-Input](https://huggingface.co/Lightricks/LTX-2)
- [OzzyGT/LTX-2.3 Distilled (9B) — Multimodal Multi-Anchor](https://huggingface.co/OzzyGT/LTX-2.3-Distilled)
- [Wan-AI/Wan2.1-T2V](https://huggingface.co/Wan-AI)
- [Wan-AI/Wan2.1-I2V](https://huggingface.co/Wan-AI)
- [SkyReels-V1-Hunyuan-I2V/T2V](https://huggingface.co/Skywork/SkyReels-V1-Hunyuan-I2V)
- [MiniMax Cloud API](https://www.minimaxi.com/)
- [Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) (video upscale/refine) on [OzzyGT/MiniMax_H3_sdnq_4bit_pruned](https://huggingface.co/OzzyGT/MiniMax_H3_sdnq_4bit_pruned) / [8bit_pruned](https://huggingface.co/OzzyGT/MiniMax_H3_sdnq_8bit_pruned), with LBH-123-AI's Comfyui_Minimax_h3_latent_Upscaler node ([MIT](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/blob/main/infer/ref2va_ic/LICENSE-upscaler-node.txt))
- [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) adapters on [OzzyGT/MiniMax_H3_sdnq_4bit_pruned](https://huggingface.co/OzzyGT/MiniMax_H3_sdnq_4bit_pruned) / [8bit_pruned](https://huggingface.co/OzzyGT/MiniMax_H3_sdnq_8bit_pruned)
- [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (video super resolution)

### Image:
- [diffusers/FLUX.2-dev-bnb-4bit](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit)
- [BFL-ML/FLUX.2-Klein-4B](https://huggingface.co/BFL-ML/FLUX.2-Klein-4B)
- [BFL-ML/FLUX.2-Klein-9B](https://huggingface.co/BFL-ML/FLUX.2-Klein-9B)
- [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
- [Kontext Relight (LoRA)](https://huggingface.co/kontext-community/relighting-kontext-dev-lora-v3)
- [FLUX Canny / Depth / Redux](https://huggingface.co/black-forest-labs)
- [Alpha-VLLM/Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0)
- [Shitao/OmniGen-v1-diffusers](https://huggingface.co/Shitao/OmniGen-v1-diffusers)
- [Qwen/Qwen-VL Image](https://huggingface.co/Qwen)
- [Qwen Image Edit](https://huggingface.co/Qwen)
- [Qwen-Image 2.1 Turbo (SDNQ 8-bit)](https://huggingface.co/OzzyGT/Qwen_Image_2_1_Turbo_sdnq_dynamic_8bit)
- [Qwen-Image 2.1 DMD2 (2 steps)](https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps)
- [Ernie / Ernie Turbo](https://huggingface.co/baidu)
- [Nucleus MOE](https://huggingface.co/NucleusAI)
- [ZImage](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
- [Schematic](https://huggingface.co/nomadoor/flux-2-klein-9B-schematic-lora)
- [Anima](https://huggingface.co/mrfatso/anima-preview3-diffusers)
- [Disty0/Ideogram-4-SDNQ-4bit-dynamic-hadamard](https://huggingface.co/Disty0/Ideogram-4-SDNQ-4bit-dynamic-hadamard)
- [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) (Ideogram 4.6 Non-Commercial), loaded from OzzyGT's SDNQ [8-bit](https://huggingface.co/OzzyGT/ideogram_4_6_dev_sdnq_dynamic_8bit) / [4-bit](https://huggingface.co/OzzyGT/ideogram_4_6_dev_sdnq_dynamic_4bit) builds
- [Ming-Image 0.1 Design](https://huggingface.co/OzzyGT/ming_image_0_1_design_diffusers)
- [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) / [-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) / [-pup](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup)
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) / [-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)
- [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), loaded from [OzzyGT's SDNQ 4-bit build](https://huggingface.co/OzzyGT/minimax_h3_image_sdnq_dynamic_4bit) with [ostris' VAE decoder](https://huggingface.co/ostris/ostris_h3_image_vae); prompt expansion with [MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE) prompts on [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct); optional [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) / [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) text encoders via [Alissonerdx/TE-PK-Minimax-H3](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3)
- [PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image), loaded from [OzzyGT/P_H3_Image_sdnq_dynamic_4bit](https://huggingface.co/OzzyGT/P_H3_Image_sdnq_dynamic_4bit)
- [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0), loaded from [visualbruno/Kandinsky-ImageSR-2.0](https://huggingface.co/visualbruno/Kandinsky-ImageSR-2.0) (fp8)
- [briaai/Fibo-2.0-dev](https://huggingface.co/briaai/Fibo-2.0-dev) / [-edit-turbo](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) (CC BY-NC 4.0), loaded from the ungated mirrors [ml-resources/Fibo-2.0-dev](https://huggingface.co/ml-resources/Fibo-2.0-dev) / [-edit-turbo](https://huggingface.co/ml-resources/Fibo-2.0-edit-turbo)

### Audio:
- [Chatterbox / Chatterbox Turbo](https://github.com/resemble-ai/chatterbox)
- [OmniVoice](https://github.com/k2-fsa/OmniVoice)
- [Plapre 3 (Danish TTS)](https://huggingface.co/syvai/plapre-3)
- [Robin (TTS, voice design, EN/JA)](https://huggingface.co/FixedSeed/Robin)
- [MOSS-TTS-v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5)
- [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3)
- [MMAudio](https://github.com/hkchengrex/MMAudio)
- [ControlFoley (controllable Foley, V2A/T2A)](https://github.com/xiaomi-research/controlfoley) ([weights](https://huggingface.co/YJX-Xiaomi/ControlFoley), CC BY-NC 4.0)
- [ACE Step](https://github.com/ace-step/ACE-Step)
- [YuE2-3B (songs with vocals)](https://huggingface.co/OzzyGT/YuE2-3B-Diffusers)
- [stabilityai/stable-audio-open-1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0)
- [Stem Splitter (demucs-onnx)](https://github.com/StemSplit/demucs-onnx)
- [SAM-Audio Large (sound isolation)](https://huggingface.co/facebook/sam-audio-large) ([code](https://github.com/facebookresearch/sam-audio))

### Background Removal:
- [BiRefNet_HR](https://huggingface.co/ZhengPeng7/BiRefNet_HR)

### Captions, Subtitles & Prompt Enhancement:
- [Florence-2-large-PromptGen](https://huggingface.co/MiaoshouAI/Florence-2-large-PromptGen-v2.0)
- [MoviiGen1.1_Prompt_Rewriter](https://huggingface.co/ZuluVision/MoviiGen1.1_Prompt_Rewriter)
- [Faster Whisper (multilingual ASR)](https://github.com/SYSTRAN/faster-whisper)
- [Whistle (tiny CPU ASR, EN/DE/FR/ES/IT/NL/PL)](https://huggingface.co/Cactus-Compute/whistle)
- [Marlin Video Captions](https://github.com/HeliosZhao/Marlin)

![PallAIdium](https://github.com/tin2tin/Generative_AI/assets/1322593/1b1b232f-00d9-4b0b-86fb-5f0f24136d2c)


