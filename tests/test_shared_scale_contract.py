"""Independent synthetic mixed-scale regression and declared-bound checks."""
import numpy as np
import pandas as pd
import pytest
from semanticavas.core import SemanticAtlas
from semanticavas.empirical import rank_existing_sounds, bootstrap_target, validate_semantic_ratings
from semanticavas.scales import ScaleSpec, normalized_mae


def test_mixed_scales_rank_and_bootstrap_agree():
    f=pd.DataFrame([dict(participant=p,stimulus=s,a=a,b=b)
                    for p in range(4) for s,a,b in [('s1',50,1),('s2',55,5)]])
    specs={'a':ScaleSpec('a',0,100),'b':ScaleSpec('b',1,5)}
    target={'a':50,'b':5}
    atlas=SemanticAtlas(f,['a','b'],scale_specs=specs)
    assert atlas.rank(target).index[0]=='s2'
    assert rank_existing_sounds(atlas.means,target,scale_specs=specs).iloc[0].stimulus=='s2'
    assert bootstrap_target(f,target,n_boot=30,scale_specs=specs).iloc[0].stimulus=='s2'
    assert atlas.bootstrap_target_choice(target,n_boot=30).idxmax()=='s2'
    with pytest.raises(ValueError,match='outside declared'):
        validate_semantic_ratings(f.assign(b=7),['a','b'],scale_specs=specs)


def test_bipolar_and_direction_without_silent_flip():
    spec=ScaleSpec('b',-3,3,'higher_is_less')
    np.testing.assert_array_equal(spec.validate([-3,0,3]),[-3,0,3])
    np.testing.assert_allclose(spec.normalize([-3,0,3],orient=True),[1,.5,0])
    with pytest.raises(ValueError):
        spec.validate([4])


def test_normalized_loss_equal_fractional_error():
    assert normalized_mae([[10,1]],[[0,0]],(np.array([0,0]),np.array([100,10])))==pytest.approx(.1)
