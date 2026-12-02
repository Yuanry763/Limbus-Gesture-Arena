"""Print verified image metadata for every supplied character asset."""

from pathlib import Path

from asset_loader import inspect_asset


ASSET_ROOT = Path(__file__).resolve().parent / "assets" / "characters"


def main() -> None:
    for character_directory in sorted(path for path in ASSET_ROOT.iterdir() if path.is_dir()):
        print(f"\n{character_directory.name}")
        for path in sorted(character_directory.iterdir()):
            if not path.is_file():
                continue
            info = inspect_asset(path)
            durations = ", ".join(str(value) for value in sorted(set(info.durations_ms)))
            filename = path.name.encode("unicode_escape").decode("ascii")
            print(
                f"  {filename}: {info.image_format} {info.size[0]}x{info.size[1]}, "
                f"{info.frame_count} frame(s), duration(s) [{durations}] ms, "
                f"transparency={'yes' if info.has_transparency else 'no'}"
            )


if __name__ == "__main__":
    main()
