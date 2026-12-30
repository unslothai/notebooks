# Unsloth Notebooks - Notebooks for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


"""The README's tables link every notebook of nb/ that the generator lists.

Pull requests that committed only their own notebooks left the regenerated README out, and 12 notebooks
could not be found from it for months.
"""

import sys
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from update_all_notebooks import _should_skip_readme_notebook, hf_course_name  # noqa: E402


def test_the_readme_links_every_notebook():
    readme = unquote((REPO_ROOT / "README.md").read_text(encoding="utf-8"))
    missing = [
        path.name
        for path in sorted((REPO_ROOT / "nb").glob("*.ipynb"))
        if hf_course_name.lower() not in path.name.lower()
        and "advanced" not in path.name.lower()
        and not _should_skip_readme_notebook(f"nb/{path.name}")
        and f"/nb/{path.name}" not in readme
    ]
    assert not missing, (
        f"README.md does not link {missing}. Run `python update_all_notebooks.py` and commit README.md "
        "and scripts/model_created_at.csv with it."
    )
