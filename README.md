# sehaj-align

Finds the start and end time of selected panktis of Sri Guru Granth Sahib Ji in Bhagat Jaswant Singh's
"SGGS Santhya Shudh Ucharan Sehaj Paath" (SikhNet), so an app can play one pankti from the original stream.

- Text: BaniDB (word for word), in `data/angs.json`.
- Audio is streamed from SikhNet with HTTP Range requests; no audio is stored here.
- Aligner: torchaudio MMS_FA forced alignment.

Run: Actions → align → Run workflow. Output: the `timings` artifact.
