# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""python -m materialite.shop_floor"""

import argparse
import os
import secrets
import sys
from pathlib import Path


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m materialite.shop_floor", description="Shop Floor: a graphical interface for Materialite, in the browser.")  # fmt: skip
    parser.add_argument("recipe", nargs="?", help="a recipe (.json) to open")
    parser.add_argument("--folder", default=str(Path.home() / "shop-floor-runs"), help="where runs are kept (default: %(default)s)")  # fmt: skip
    parser.add_argument("--port", type=int, default=0, help="port on this computer (default: a free one)")  # fmt: skip
    parser.add_argument("--no-browser", action="store_true", help="only print the address")  # fmt: skip
    given = parser.parse_args(arguments)
    sys.argv = sys.argv[:1]  # trame reads the command line too
    os.environ.setdefault("TRAME_DISABLE_V3_WARNING", "1")

    from .app import App
    from .screen import build

    app = App(given.folder)
    build(app)
    if given.recipe:
        problem = app.open_recipe(given.recipe)
        if problem:
            app.leave()
            parser.error(f"{given.recipe}: {problem}")
    key = os.environ.get("SHOP_FLOOR_KEY") or secrets.token_urlsafe(16)
    server = app.server
    server.cli.set_defaults(authKey=key)
    app.state.address = f"/?secret={key}"

    @server.controller.add("on_server_ready")
    def ready(**_):
        address = f"http://127.0.0.1:{server.port}/?secret={key}"
        print(f"\n  Shop Floor is at {address}\n  Runs are kept in {app.runs.folder}\n  Ctrl+C ends it.\n", flush=True)  # fmt: skip
        if not given.no_browser:
            import webbrowser

            webbrowser.open(address)

    server.controller.on_server_ready.add_task(app.loop)
    try:
        server.start(port=given.port, host="127.0.0.1", open_browser=False, show_connection_info=False, timeout=0)  # fmt: skip
    except KeyboardInterrupt:
        pass
    finally:
        app.leave()


if __name__ == "__main__":
    main()
