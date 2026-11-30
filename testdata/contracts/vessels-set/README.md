A placeholder for a vessel set, so that `scene-vessels.json` resolves its `path` to a directory
that exists. The contracts crate only resolves the path; the Arrow graphs under `graphs/` are read
by the vessels crate, whose tests write their own.
