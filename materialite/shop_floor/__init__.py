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

"""
Shop Floor: Materialite in a browser window.

Start it with ``python -m materialite.shop_floor``.

    recipe      an ordered list of steps with settings, saved as JSON
    registry    what the steps are called, what they need and make, and the calls they stand for
    script      calls that can be run or printed as Python
    checks      what is wrong with a recipe before it runs
    worker      the process that calculates; jobs starts, watches and stops it
    app         the screen

Everything but `app` and `view` works without a screen:

    from materialite.shop_floor.recipe import Recipe
    recipe = Recipe.load("pull_test.json")
    print(recipe.script())

This file imports nothing, so that `import materialite` stays as light as it was.
"""
