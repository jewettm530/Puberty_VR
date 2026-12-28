"""Guard against accidentally including excluded subjects in poster curves."""

# Shared project modules
import sys as _pipeline_sys
from pathlib import Path as _PipelinePath
_pipeline_scripts = _PipelinePath(__file__).resolve().parents[2] / "scripts"
_pipeline_sys.path[:0] = [str(_pipeline_scripts / "setup"), str(_pipeline_scripts)]

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/learning_rate'))
from plot_poster_learning_figures import prepare_included_curves


def example():
    rows=[]
    for subject in [1,2,99]:
        for session in [1,2]:
            for trial in range(1,19):
                rows.append(dict(subject_id=subject,session=session,trial=trial,
                    optimal=1. if subject==99 else .5,n_trials=10,mode='rt200_primary'))
    return pd.DataFrame(rows)


def test_excluded_subject_cannot_affect_curve():
    filtered=prepare_included_curves(example(),{1,2})
    assert set(filtered.subject_id)=={1,2}
    assert filtered.optimal.mean()==.5


def test_incomplete_eligible_pair_is_rejected():
    d=example();d=d[~((d.subject_id==1)&(d.session==2))]
    try:prepare_included_curves(d,{1,2})
    except ValueError:return
    raise AssertionError('Missing eligible session was not detected')


if __name__=='__main__':
    test_excluded_subject_cannot_affect_curve()
    test_incomplete_eligible_pair_is_rejected()
    print('Both included-only curve checks passed.')
