import fire  # type: ignore[import-untyped]

from .cli import Cli

if __name__ == "__main__":
    try:
        fire.Fire(Cli)
    except Exception as err:
        print("ERROR: An error has occured !", err)
