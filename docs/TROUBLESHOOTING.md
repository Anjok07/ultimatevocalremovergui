# Troubleshooting

The Help Guide inside UVR6 has a Troubleshooting section with more than is listed here. To open it, click the question mark button or press F1.

## Windows Says "Windows protected your PC"

The installers are not signed yet, so Windows may show this when you start one. Click **More info**, then **Run anyway**. Please only download UVR from the [release page](https://github.com/Anjok07/ultimatevocalremovergui/releases/latest) or from [ultimatevocalremover.com](https://ultimatevocalremover.com).

## Setup Says the Installer Doesn't Match My Card

Each installer is made for one group of graphics cards. If you pick one that doesn't match your card, Setup tells you which one does before anything is installed. See [Installation](INSTALLATION.md) for the list.

## GPU Conversion Is Grayed Out

UVR found no graphics card it can use, so it runs on the processor (CPU), which is slower. Each kind of card needs the version of UVR made for it:

- **NVIDIA:** the regular version of UVR. The RTX 50 series has its own installer. If you have the right version and it's still grayed out, update the card's driver and restart UVR.
- **AMD Radeon:** the AMD version for the RX 7000 and RX 9000 series, and the DirectML version for older cards.
- **Intel:** the DirectML version.

## The Graphics Card Runs Out of Memory

A separation or an ensemble doesn't end in an error. UVR lowers the batch size and runs the model again, and if nothing smaller is left, it finishes the job on the processor. That's slower, but the run finishes. The console reports each step.

To keep your runs on the graphics card, where they are faster:

1. Close other programs that use the graphics card.
2. Choose the Conservative Memory profile on the General page of the Settings Guide.

## GPU Safe Mode

If your screen went black, your computer restarted, or UVR6 froze during a run on your graphics card, try GPU Safe Mode. You'll find it in the Settings Guide on the General page, under Performance Profile. It processes one piece at a time, keeps UVR6 within the graphics memory that was free when the run began, and lets the card rest between pieces.

GPU Safe Mode never changes the sound. It only costs time, roughly a quarter more. It can't fix a failing power supply or a faulty driver, but it lowers the load so those problems are less likely to show up.

## The Logs

If something goes wrong, UVR6 keeps two logs that tell us what happened. Both are in the Settings Guide, which you open with the wrench button or Ctrl+, (Control and the comma key).

- **Error Log:** after an error, this page shows the message, the technical details and the settings you were using. Copy Log puts it on your clipboard, and Save Log... saves it to a text file.
- **Process Log:** a record of your recent runs. It shows the model, the device, how long each step took and how each run ended. It's most helpful when a run was slow or behaved strangely.

Both logs are always in English, whatever language UVR6 is set to, so we can read them when you send them.

## Reporting an Issue

Please report issues on the [GitHub Issues](https://github.com/Anjok07/ultimatevocalremovergui/issues) page and include:

1. The Error Log. Add the Process Log too if a run was slow or didn't finish.
2. The model and the settings you used.
3. Your version of Windows and your graphics card.
4. Which installer you used (for example, UVR6 for AMD Radeon).

The more detail you give, the faster we can find the problem. An issue without the Error Log is very hard to track down.
