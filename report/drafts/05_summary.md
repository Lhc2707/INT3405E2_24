# Heat-balance control across climates in the Smart Buildings Competition

## Abstract

We study a heat-balance controller that combines an observer for shared walls with offline parameter search. On eight local scenarios, the selected notebook ver 9 (V8-Cloud) achieved 0.01115323 penalty per step. A dispatch extension reduced the mean by 0.0323%. In a separate V6 experiment on four monthly scenarios, combining four parameter changes reduced the penalty by 0.568% against gain only. Both improvements reversed when one scenario was removed. No matched submission receipt establishes the leaderboard performance of the selected artifact. [evidence: F01, F02, A03, A05, M04]

## 7 Conclusion

The selected notebook combines the public controller with graph-based occupancy inference and offline parameter calibration. Better forecast accuracy did not change reward in two Fairbanks months. The V6 bundle and V8.5-Core improved their respective local means, with considerable sensitivity to climate. The experiments do not establish that one configuration generalizes best. [evidence: B01, F01, A03, A05, A07, M05]
