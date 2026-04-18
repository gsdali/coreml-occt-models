"""Entry point so `python -m Python <cmd>` works. The user-facing
module name in README is `coreml_occt_models`; install the repo as an
editable package to expose that alias:

    pip install -e .

then run `python -m coreml_occt_models ...`.
"""

from cli import main

if __name__ == "__main__":
    main()
