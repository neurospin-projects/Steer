# Exp69, table 4: the three criteria

Preferences are written R/U1/U2. 54E and A1 use the four heads; the selected score is measured on the seed left out, with the preference chosen on the selection scores of the two other seeds. Baselines use their own best representation by the selection score. Values in brackets: 95 % interval over test units; in parentheses: the three seeds.

## 5-10 % of the labels

| Dataset | Task | Model | 1 Steering exists | 2 Reproducible preference | 3 Against the strongest baseline | Criteria met |
|---|---|---|---|---|---|---|
| TriFeature | shape | 54E | yes | yes | inconclusive | 2 of 3 |
| TriFeature | shape | A1 | yes | yes | inconclusive | 2 of 3 |
| TriFeature | deformation | 54E | yes | yes | outperforming | **all three** |
| TriFeature | deformation | A1 | yes | inconclusive | outperforming | 2 of 3 |
| TriFeature | texture | 54E | yes | yes | inconclusive | 2 of 3 |
| TriFeature | texture | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb, our probe | macro F1, mean of genres | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb, our probe | macro F1, mean of genres | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | action | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | action | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | adventure | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | adventure | A1 | inconclusive | yes | inconclusive | 1 of 3 |
| MM-IMDb | animation | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | animation | A1 | inconclusive | no | underperforming | 0 of 3 |
| MM-IMDb | biography | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | biography | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | comedy | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | comedy | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | crime | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | crime | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | documentary | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | documentary | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | drama | 54E | yes | no | inconclusive | 1 of 3 |
| MM-IMDb | drama | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | family | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | family | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | fantasy | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | fantasy | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | history | 54E | yes | no | underperforming | 1 of 3 |
| MM-IMDb | history | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | horror | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | horror | A1 | inconclusive | yes | inconclusive | 1 of 3 |
| MM-IMDb | music | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | music | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | musical | 54E | no | no | underperforming | 0 of 3 |
| MM-IMDb | musical | A1 | inconclusive | yes | inconclusive | 1 of 3 |
| MM-IMDb | mystery | 54E | yes | no | underperforming | 1 of 3 |
| MM-IMDb | mystery | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | romance | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | romance | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | sci-fi | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | sci-fi | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | thriller | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | thriller | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | war | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | war | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | mean over genres | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | mean over genres | A1 | yes | yes | inconclusive | 2 of 3 |
| MOSEI non-neutral sentiment, own pipeline | non-neutral sentiment | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI non-neutral sentiment, own pipeline | non-neutral sentiment | A1 | no | no | underperforming | 0 of 3 |
| MOSEI non-neutral sentiment, FactorCL pipeline | non-neutral sentiment | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI non-neutral sentiment, FactorCL pipeline | non-neutral sentiment | A1 | no | yes | underperforming | 1 of 3 |
| MOSEI non-neutral sentiment, CoMM pipeline | non-neutral sentiment | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI non-neutral sentiment, CoMM pipeline | non-neutral sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | sentiment | 54E | no | inconclusive | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | happy | 54E | no | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | happy | A1 | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, own pipeline | sad | 54E | no | inconclusive | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | sad | A1 | no | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | anger | 54E | no | inconclusive | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | anger | A1 | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, own pipeline | surprise | 54E | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | surprise | A1 | no | yes | underperforming | 1 of 3 |
| MOSEI multitask, own pipeline | disgust | 54E | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | disgust | A1 | no | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | fear | 54E | no | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | fear | A1 | no | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | sentiment | 54E | inconclusive | inconclusive | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | sentiment | A1 | no | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | happy | 54E | no | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | happy | A1 | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, FactorCL pipeline | sad | 54E | inconclusive | yes | underperforming | 1 of 3 |
| MOSEI multitask, FactorCL pipeline | sad | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | anger | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, FactorCL pipeline | anger | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | surprise | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, FactorCL pipeline | surprise | A1 | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, FactorCL pipeline | disgust | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, FactorCL pipeline | disgust | A1 | inconclusive | inconclusive | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | fear | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, FactorCL pipeline | fear | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, CoMM pipeline | sentiment | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, CoMM pipeline | sentiment | A1 | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, CoMM pipeline | happy | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, CoMM pipeline | happy | A1 | yes | inconclusive | underperforming | 1 of 3 |
| MOSEI multitask, CoMM pipeline | sad | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, CoMM pipeline | sad | A1 | no | no | underperforming | 0 of 3 |
| MOSEI multitask, CoMM pipeline | anger | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, CoMM pipeline | anger | A1 | no | no | underperforming | 0 of 3 |
| MOSEI multitask, CoMM pipeline | surprise | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, CoMM pipeline | surprise | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, CoMM pipeline | disgust | 54E | yes | yes | inconclusive | 2 of 3 |
| MOSEI multitask, CoMM pipeline | disgust | A1 | no | yes | underperforming | 1 of 3 |
| MOSEI multitask, CoMM pipeline | fear | 54E | yes | inconclusive | inconclusive | 1 of 3 |
| MOSEI multitask, CoMM pipeline | fear | A1 | no | no | underperforming | 0 of 3 |
| MOSEI sentiment, own pipeline | sentiment | 54E | no | inconclusive | underperforming | 0 of 3 |
| MOSEI sentiment, own pipeline | sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI sentiment, FactorCL pipeline | sentiment | 54E | inconclusive | inconclusive | underperforming | 0 of 3 |
| MOSEI sentiment, FactorCL pipeline | sentiment | A1 | no | no | underperforming | 0 of 3 |
| MOSEI sentiment, CoMM pipeline | sentiment | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI sentiment, CoMM pipeline | sentiment | A1 | yes | yes | underperforming | 2 of 3 |
| UR-FUNNY, own pipeline | humor | 54E | no | no | inconclusive | 0 of 3 |
| UR-FUNNY, own pipeline | humor | A1 | inconclusive | no | inconclusive | 0 of 3 |
| UR-FUNNY, FactorCL pipeline | humor | 54E | inconclusive | inconclusive | inconclusive | 0 of 3 |
| UR-FUNNY, FactorCL pipeline | humor | A1 | no | no | inconclusive | 0 of 3 |
| UR-FUNNY, CoMM pipeline | humor | 54E | inconclusive | no | underperforming | 0 of 3 |
| UR-FUNNY, CoMM pipeline | humor | A1 | no | no | inconclusive | 0 of 3 |
| MOSI, FactorCL pipeline | sentiment | 54E | no | yes | underperforming | 1 of 3 |
| MOSI, FactorCL pipeline | sentiment | A1 | inconclusive | yes | underperforming | 1 of 3 |
| MOSI, CoMM pipeline | sentiment | 54E | inconclusive | no | underperforming | 0 of 3 |
| MOSI, CoMM pipeline | sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MUsTARD, FactorCL pipeline | sarcasm | 54E | inconclusive | no | inconclusive | 0 of 3 |
| MUsTARD, FactorCL pipeline | sarcasm | A1 | inconclusive | no | underperforming | 0 of 3 |
| MUsTARD, CoMM pipeline | sarcasm | 54E | inconclusive | no | inconclusive | 0 of 3 |
| MUsTARD, CoMM pipeline | sarcasm | A1 | no | no | inconclusive | 0 of 3 |

## 100 % of the labels

| Dataset | Task | Model | 1 Steering exists | 2 Reproducible preference | 3 Against the strongest baseline | Criteria met |
|---|---|---|---|---|---|---|
| TriFeature | shape | 54E | yes | yes | inconclusive | 2 of 3 |
| TriFeature | shape | A1 | no | inconclusive | inconclusive | 0 of 3 |
| TriFeature | deformation | 54E | yes | yes | outperforming | **all three** |
| TriFeature | deformation | A1 | yes | no | inconclusive | 1 of 3 |
| TriFeature | texture | 54E | yes | yes | inconclusive | 2 of 3 |
| TriFeature | texture | A1 | yes | inconclusive | underperforming | 1 of 3 |
| MM-IMDb, released multilabel probe | weighted F1, 23 genres | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb, released multilabel probe | weighted F1, 23 genres | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb, released multilabel probe | macro F1, 23 genres | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb, released multilabel probe | macro F1, 23 genres | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | action | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | action | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | adventure | 54E | yes | no | inconclusive | 1 of 3 |
| MM-IMDb | adventure | A1 | inconclusive | no | underperforming | 0 of 3 |
| MM-IMDb | animation | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | animation | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | biography | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | biography | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | comedy | 54E | yes | no | underperforming | 1 of 3 |
| MM-IMDb | comedy | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | crime | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | crime | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | documentary | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | documentary | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | drama | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | drama | A1 | yes | no | inconclusive | 1 of 3 |
| MM-IMDb | family | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | family | A1 | inconclusive | yes | underperforming | 1 of 3 |
| MM-IMDb | fantasy | 54E | yes | no | underperforming | 1 of 3 |
| MM-IMDb | fantasy | A1 | yes | no | inconclusive | 1 of 3 |
| MM-IMDb | film-noir | 54E | no | inconclusive | underperforming | 0 of 3 |
| MM-IMDb | film-noir | A1 | inconclusive | inconclusive | underperforming | 0 of 3 |
| MM-IMDb | history | 54E | inconclusive | no | underperforming | 0 of 3 |
| MM-IMDb | history | A1 | inconclusive | no | underperforming | 0 of 3 |
| MM-IMDb | horror | 54E | yes | no | inconclusive | 1 of 3 |
| MM-IMDb | horror | A1 | no | no | inconclusive | 0 of 3 |
| MM-IMDb | music | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | music | A1 | no | no | underperforming | 0 of 3 |
| MM-IMDb | musical | 54E | inconclusive | no | inconclusive | 0 of 3 |
| MM-IMDb | musical | A1 | no | yes | underperforming | 1 of 3 |
| MM-IMDb | mystery | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | mystery | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | romance | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | romance | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | sci-fi | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | sci-fi | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | short | 54E | inconclusive | no | underperforming | 0 of 3 |
| MM-IMDb | short | A1 | yes | no | underperforming | 1 of 3 |
| MM-IMDb | sport | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | sport | A1 | yes | no | underperforming | 1 of 3 |
| MM-IMDb | thriller | 54E | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | thriller | A1 | yes | yes | inconclusive | 2 of 3 |
| MM-IMDb | war | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | war | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | western | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | western | A1 | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | mean over genres | 54E | yes | yes | underperforming | 2 of 3 |
| MM-IMDb | mean over genres | A1 | yes | yes | underperforming | 2 of 3 |
| MOSEI non-neutral sentiment, own pipeline | non-neutral sentiment | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI non-neutral sentiment, own pipeline | non-neutral sentiment | A1 | yes | no | underperforming | 1 of 3 |
| MOSEI non-neutral sentiment, FactorCL pipeline | non-neutral sentiment | 54E | no | no | underperforming | 0 of 3 |
| MOSEI non-neutral sentiment, FactorCL pipeline | non-neutral sentiment | A1 | no | no | underperforming | 0 of 3 |
| MOSEI non-neutral sentiment, CoMM pipeline | non-neutral sentiment | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI non-neutral sentiment, CoMM pipeline | non-neutral sentiment | A1 | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, own pipeline | sentiment | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, own pipeline | sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | happy | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, own pipeline | happy | A1 | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, own pipeline | sad | 54E | yes | no | inconclusive | 1 of 3 |
| MOSEI multitask, own pipeline | sad | A1 | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, own pipeline | anger | 54E | inconclusive | yes | inconclusive | 1 of 3 |
| MOSEI multitask, own pipeline | anger | A1 | no | no | inconclusive | 0 of 3 |
| MOSEI multitask, own pipeline | surprise | 54E | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | surprise | A1 | no | no | underperforming | 0 of 3 |
| MOSEI multitask, own pipeline | disgust | 54E | yes | yes | inconclusive | 2 of 3 |
| MOSEI multitask, own pipeline | disgust | A1 | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, own pipeline | fear | 54E | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, own pipeline | fear | A1 | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | sentiment | 54E | no | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | happy | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, FactorCL pipeline | happy | A1 | yes | inconclusive | underperforming | 1 of 3 |
| MOSEI multitask, FactorCL pipeline | sad | 54E | no | inconclusive | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | sad | A1 | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | anger | 54E | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | anger | A1 | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | surprise | 54E | no | no | underperforming | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | surprise | A1 | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | disgust | 54E | inconclusive | inconclusive | inconclusive | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | disgust | A1 | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, FactorCL pipeline | fear | 54E | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, FactorCL pipeline | fear | A1 | no | no | inconclusive | 0 of 3 |
| MOSEI multitask, CoMM pipeline | sentiment | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI multitask, CoMM pipeline | sentiment | A1 | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, CoMM pipeline | happy | 54E | yes | yes | underperforming | 2 of 3 |
| MOSEI multitask, CoMM pipeline | happy | A1 | yes | yes | inconclusive | 2 of 3 |
| MOSEI multitask, CoMM pipeline | sad | 54E | yes | no | inconclusive | 1 of 3 |
| MOSEI multitask, CoMM pipeline | sad | A1 | yes | no | inconclusive | 1 of 3 |
| MOSEI multitask, CoMM pipeline | anger | 54E | inconclusive | no | inconclusive | 0 of 3 |
| MOSEI multitask, CoMM pipeline | anger | A1 | no | no | inconclusive | 0 of 3 |
| MOSEI multitask, CoMM pipeline | surprise | 54E | inconclusive | inconclusive | underperforming | 0 of 3 |
| MOSEI multitask, CoMM pipeline | surprise | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI multitask, CoMM pipeline | disgust | 54E | yes | no | inconclusive | 1 of 3 |
| MOSEI multitask, CoMM pipeline | disgust | A1 | inconclusive | yes | inconclusive | 1 of 3 |
| MOSEI multitask, CoMM pipeline | fear | 54E | no | no | inconclusive | 0 of 3 |
| MOSEI multitask, CoMM pipeline | fear | A1 | no | no | inconclusive | 0 of 3 |
| MOSEI sentiment, own pipeline | sentiment | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI sentiment, own pipeline | sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI sentiment, FactorCL pipeline | sentiment | 54E | no | no | underperforming | 0 of 3 |
| MOSEI sentiment, FactorCL pipeline | sentiment | A1 | inconclusive | no | underperforming | 0 of 3 |
| MOSEI sentiment, CoMM pipeline | sentiment | 54E | yes | no | underperforming | 1 of 3 |
| MOSEI sentiment, CoMM pipeline | sentiment | A1 | yes | yes | underperforming | 2 of 3 |
| UR-FUNNY, own pipeline | humor | 54E | no | no | inconclusive | 0 of 3 |
| UR-FUNNY, own pipeline | humor | A1 | inconclusive | no | inconclusive | 0 of 3 |
| UR-FUNNY, FactorCL pipeline | humor | 54E | inconclusive | no | inconclusive | 0 of 3 |
| UR-FUNNY, FactorCL pipeline | humor | A1 | inconclusive | no | inconclusive | 0 of 3 |
| UR-FUNNY, CoMM pipeline | humor | 54E | inconclusive | yes | inconclusive | 1 of 3 |
| UR-FUNNY, CoMM pipeline | humor | A1 | no | no | inconclusive | 0 of 3 |
| MOSI, FactorCL pipeline | sentiment | 54E | no | no | underperforming | 0 of 3 |
| MOSI, FactorCL pipeline | sentiment | A1 | no | no | underperforming | 0 of 3 |
| MOSI, CoMM pipeline | sentiment | 54E | yes | no | underperforming | 1 of 3 |
| MOSI, CoMM pipeline | sentiment | A1 | yes | inconclusive | underperforming | 1 of 3 |
| MUsTARD, FactorCL pipeline | sarcasm | 54E | no | no | underperforming | 0 of 3 |
| MUsTARD, FactorCL pipeline | sarcasm | A1 | inconclusive | no | underperforming | 0 of 3 |
| MUsTARD, CoMM pipeline | sarcasm | 54E | inconclusive | no | inconclusive | 0 of 3 |
| MUsTARD, CoMM pipeline | sarcasm | A1 | yes | no | inconclusive | 1 of 3 |
