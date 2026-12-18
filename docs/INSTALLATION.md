# Installing UVR6

UVR6 runs on Windows and on the Mac. On Windows, it needs a 64-bit version of Windows 10 or Windows 11. For the Mac, see [Mac](#mac) below. All downloads are on the [release page](https://github.com/Anjok07/ultimatevocalremovergui/releases/latest).

## Which Installer Is Mine?

| Installer | Graphics Cards | Download Size |
|---|---|---|
| **UVR6** | NVIDIA GeForce GTX 900 series up to RTX 40 series. Also the one to pick if your computer has no supported graphics card. UVR then runs on the processor. | About 1.8 GB, one file |
| **UVR6 for RTX 50 Series** | NVIDIA GeForce RTX 50 series | About 1.9 GB, in two files |
| **UVR6 for AMD Radeon** | AMD Radeon RX 7000 and RX 9000 series | About 3.1 GB, in three files |
| **UVR6 DirectML** | Older AMD Radeon cards (RX 400 up to RX 6000 series) and Intel Arc, on Windows 10 version 2004 or newer | About 350 MB, one file |

Please Note:
- If an installer comes in more than one file, download all of its files into the same folder, then run the .exe file.
- If you pick an installer that doesn't match your card, Setup tells you which one does before anything is installed.
- DirectML is slower than the NVIDIA and AMD Radeon versions. If you have an NVIDIA card, use the regular UVR6 installer.
- The AMD Radeon version can also use RX 6000 and RX 5000 cards, but that's experimental. An RX 6800 XT passed every test. Nobody has tried an RX 5000 card yet. DirectML is still the safe choice for them.

## Windows May Show a Warning

The installers are not signed yet, so Windows may say "Windows protected your PC" when you start one. Click **More info**, then **Run anyway**.

Please only download UVR from the release page or from one of our official websites: [uvr6.ai](https://uvr6.ai), [ultimatevocalremover.com](https://ultimatevocalremover.com) and [ultimatevocalremover.ai](https://ultimatevocalremover.ai). Those are the only official downloads. To make sure a file is the one I uploaded, compare it with the checksums on the release page.

## UVR5 Stays

You can have UVR5 and UVR6 installed side by side. Installing UVR6 does not remove or change UVR5.

UVR6 installs in its own folder, so your UVR5 models and settings are not in it at first. UVR6 asks once, the first time it opens on a computer with UVR5, whether you'd like to bring them over. You can also do it later with **Bring Over from UVR5** on the General page of the Settings Guide (the wrench button). Nothing in UVR5 is changed, moved or deleted.

## Your First Start

One model comes with every installer: **UVR-MDX-NET Inst HQ 5**. It's already chosen when UVR6 opens for the first time, so you can separate a song right away.

1. **Select Input:** choose a song, several songs or a whole folder.
2. **Select Output:** choose the folder the stems will be saved to.
3. **Choose Model:** keep the one that's there, or open the list and choose Download More Models to get others from the Download Center.
4. **Start Processing.**

When it's done, the Play button beside Start Processing opens the Finished Results player, where you can listen to the stems and mix them.

Please Note:
- The other models are downloaded from the Download Center inside UVR6, so plan for extra disk space.
- The installer has a check box, **Add UVR to the command line (PATH)**. It's off unless you tick it. See the [command line guide](COMMAND_LINE.md).
- Everything runs on your own computer. Your audio never leaves it.

## Mac

UVR6 for Mac comes as two apps. Pick the one that matches your Mac:

| Download | Macs | macOS |
|---|---|---|
| **UVR6 for Apple Silicon**, `Ultimate_Vocal_Remover_v6_0_3_MacOS_arm64.dmg` | Macs with an M1 chip or newer | Ventura 13.4 or newer |
| **UVR6 for Intel**, `Ultimate_Vocal_Remover_v6_0_3_MacOS_x86_64.dmg` | Macs with an Intel processor | Monterey 12 or newer |

UVR6 for Mac isn't signed with Apple yet, so macOS stops it the first time you open it. You only need to do this once.

1. Open the .dmg file and drag **Ultimate Vocal Remover 6** into your Applications folder.
2. Open it. macOS says it can't open it. Click **Done**.
3. Open **System Settings** and go to **Privacy & Security**.
4. Scroll down to Security. You'll see a line about Ultimate Vocal Remover 6. Click **Open Anyway** beside it.
5. Enter your password or use Touch ID, then click **Open Anyway** again.

UVR6 opens normally from then on. On macOS Monterey, step 3 is System Preferences, then Security & Privacy, then the General tab.

**Updating later:** quit UVR6, drag the new version into Applications and click **Replace**. Your models and settings aren't inside the app, so they stay where they are.

## Linux

Linux comes after the Mac version. Until then, UVR v5.6 is the one to use there: [UVR v5.6 downloads](https://github.com/Anjok07/ultimatevocalremovergui/releases/tag/v5.6).
