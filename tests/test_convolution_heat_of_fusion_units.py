# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""The warning of the convolution models for a heat of fusion that is per kg."""

import warnings

import pytest
from cupy_stand_in import load_gpu_model

MODELS = [
    ("convolution_model", "ConvolutionModel"),
    ("convolution_gpu_model", "ConvolutionGPUModel"),
    ("convolution_microstructure_model", "ConvolutionMicrostructureGPUModel"),
]
PER_KG = r"The heat of fusion is per volume, in J/m\^3.*looks like one in J/kg"


def make_model(names, heat_of_fusion):
    module_name, class_name = names
    if module_name == "convolution_model":
        import materialite.models.convolution_model as module
    else:
        module = load_gpu_model(module_name)
    return getattr(module, class_name)(
        enthalpy_props={
            "vapor_temperature": 3200.0,
            "heat_of_fusion": heat_of_fusion,
            "heat_of_vapor": 4.0e10,
            "melt_range": 70.0,
            "vapor_range": 10.0,
        }
    )


@pytest.mark.parametrize("names", MODELS, ids=["cpu", "gpu", "microstructure"])
@pytest.mark.parametrize("heat_of_fusion", [2.1e5, 1.0, 9.9e6])
def test_a_heat_of_fusion_per_kg_gives_one_warning(names, heat_of_fusion):
    with pytest.warns(UserWarning, match=PER_KG) as caught:
        make_model(names, heat_of_fusion)

    assert len(caught) == 1
    # it points at the line that made the model
    assert caught[0].filename == __file__
    assert f"{heat_of_fusion:g}" in str(caught[0].message)


@pytest.mark.parametrize("names", MODELS, ids=["cpu", "gpu", "microstructure"])
@pytest.mark.parametrize("heat_of_fusion", [0, 0.0, 1.0e7, 1.5e9])
def test_no_warning_without_latent_heat_or_with_one_per_volume(names, heat_of_fusion):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = make_model(names, heat_of_fusion)

    assert model.heat_of_fusion == heat_of_fusion


@pytest.mark.parametrize("names", MODELS, ids=["cpu", "gpu", "microstructure"])
def test_the_default_model_does_not_warn(names):
    module_name, class_name = names
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if module_name == "convolution_model":
            import materialite.models.convolution_model as module
        else:
            module = load_gpu_model(module_name)
        getattr(module, class_name)()
