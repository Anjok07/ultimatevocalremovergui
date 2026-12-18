# What UVR6 Can Do

This is a short tour. The Help Guide inside UVR6 explains every option: what it does, when to use it, and what to pick when you're unsure. To open it, click the question mark button or press F1. You can also hover over any option for a short description.

## Separation, Ensemble and Audio Tools

The selector under the banner switches between three workflows:

- **Separation:** runs one model on your songs. Every installed model is in the Choose Model list, with its architecture shown beside it.
- **Ensemble:** runs several models on the same song and merges their results. It takes longer, but it usually sounds cleaner than any single model.
- **Audio Tools:** everything that isn't a separation, from merging files to restoring and upscaling audio. See [Audio Tools](AUDIO_TOOLS.md).

Note for UVR5 users: The process methods (VR Architecture, MDX-Net, Demucs) still run underneath. The model you pick decides which one is used, so your presets and saved settings mean what they always did.

UVR6 runs VR, MDX-Net, MDX23C, BS-Roformer, Mel-Band Roformer, SpatialFormer, DeFormer, SCNet, Bandit and Demucs models. The Roformers are among the cleanest models available today.

## Ensemble Mode and Model Weights

Choose a stem pair, a way to merge and two or more models. Different models make different mistakes, so the merged result is usually cleaner than any one of them.

New in UVR6: right click the model list and choose **Model Weights** to make a model count more than the others. Each ticked model has a slider from 1 to 10. A model with a weight of 2 counts twice, the same as adding its output two times.

Please Note:
- Weights only count with the Average algorithms. The others ignore them.
- The weights can't be changed while a run is going.

## Finished Results and Practice

When a run is done, the Play button beside Start Processing opens your stems in a player. Each stem has its own waveform, with mute, solo, pan and volume. Export Mix saves the mix exactly as you hear it.

To play or sing along, open the **Practice** bar under the stems. You can move the whole song up or down by up to 12 semitones and repeat the part between two points. Your stems on disk are never changed.

## Download Center

Every model published for UVR, in one table. A few are grayed out with a Sign in tag, because their makers ask you to accept their terms first. UVR opens their page for you. Filter it by model family and by what the model is for, sort it, search it, tick the models you want and press Download. Each one is saved into the right folder and is ready to use.

You can also install a model yourself with **Install Model**, from a file you downloaded or from the link of a model's Hugging Face page.

## Themes, Text Size and Accessibility

- **Themes:** twenty-two to choose from. Eleven dark ones, each with a light theme to match. The sun and moon switch on the banner flips between a theme and its match. UVR Classic brings back UVR5's grays, fonts and capital headings.
- **Font and Text Size:** seven fonts, and five text sizes from Compact to Huge.
- **Accessibility:** UVR works with a screen reader and from the keyboard alone. Reduce motion, Announce progress to screen readers and High contrast outlines are on the General page of the Settings Guide.

## Languages

English, Spanish, French, Chinese (Simplified), Korean, Brazilian Portuguese and Japanese, the Help Guide included. You can also install a language someone else made: Install Language, under More Languages on the General page, checks the file first. To translate UVR yourself, choose Save Language Template in the same menu. The note at the top of the file explains how to fill it in. The console and the logs stay in English, so they can be read when you send them in.

## Graphics Cards and Memory

UVR6 uses your graphics card when it can. If a song doesn't fit on your card, UVR6 makes room or moves to the processor and finishes the job. See [Troubleshooting](TROUBLESHOOTING.md) for GPU Safe Mode.

## The Command Line

`UVR_CLI.exe` does what the Separation and Ensemble workflows do, without opening the window. See the [command line guide](COMMAND_LINE.md).
