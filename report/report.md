# Forecasting the VIX Five Trading Days Ahead

Cristian Calix | FIN 410: Data Mining and Machine Learning in Finance | Project 2 | Fall 2026

<!-- AI assistance on this report was limited to light editing and checking. See ai_log/ai_agent_log.md. -->

## 1. Summary

This came about as a result of me just doing my own investment monitoring. The idea was to see if I could use ML to get a better sense of what volatility would look like going into the following week. Specifically I wanted to forecast the VIX closing value 5 trading days out. I took 9,327 daily observations from Cboe and looked at persistence, linear autoregression and gradient boosting. Gradient boosting had the lowest MAE over the test period (3.3% better than persistence). I'd certainly say that's a useful result for research purposes but not quite enough to establish a real forecasting edge.

## 2. Data and Setup

The VIX (the so-called ‘fear index’) is a measure of the annualized expected volatility of the S&P 500 over the next ~30 days. I was looking at how that index would play out over the next 5 trading days. Two very different time frames. It was a forecast of the VIX's future value, not a forecast of the market's direction.

I went with Cboe on the basis of a recommendation from my AI assistant. Cboe also publishes the VIX so I had the historical data straight from the source. The dataset spanned pretty much 37 years (Jan 2 1990 to Nov 30 2026). The code freezes the data at the Nov 30 cut-off, uses the daily close and does some checks for duplicates, missing values and non-positive values. As I haven't checked Cboe's redistribution rights I've opted to download the data rather than include it in the repo.

I approved three time periods prior to looking at the results: training (1990 to 2014), validation (2015 to 2019) and testing (2020 to November 2026). The notion was that the models would be trained on historical data and then assessed on their performance in later years. A random split could potentially result in future information being present in the training set. The code also removes any rows where the 5 day ahead target crosses either the training or validation boundary as another attempt to prevent data leakage.

![Historical VIX and chronological data split](../results/figures/01_vix_history_split.png)

*Figure 1. VIX closing levels and the chronological split.*

## 3. Models and Methodology

Before we get on to the more complex models we needed a simple model to benchmark them against. The persistence model simply assumes that the VIX will be the same five trading days from now as it is today. If it's at 25 today the forecast is 25 five days from now. It requires absolutely no training so it's a useful benchmark against which to judge whether the added complexity of the other models is worth it.

The next model was linear autoregression. Rather than just looking at today's close it does a linear regression on the last 10 daily closes (including today's close) to forecast the VIX 5 days out. I tried 5 lags (1, 2, 5, 10 and 21) and the 10 lag model gave the lowest validation error.

Gradient boosting is different. It uses 20 features derived from historical VIX data (recent closing values, log changes, moving averages, relative values to the moving averages, measures of recent volatility etc). It builds an ensemble of decision trees, each one in the ensemble attempting to reduce the errors of the one before it.

One of the key decisions was to forecast the change in the VIX rather than the VIX level itself. Decision trees have a very poor ability to extrapolate. The approach was to take today's closing value and add on the predicted change. That gives you a forecast that is based on today's market. If today's VIX is 25 and the predicted change is minus 2 then your forecast is 23.

I used the 2015-2019 validation period to compare eight gradient boosting configurations. The configuration we went with was 200 trees, a learning rate of 0.03 and a max tree depth of 2. With that configuration we retrained the models on the combined training and validation data. The final test period was held completely separate from that.

## 4. Findings

I looked at 1,766 forecasts using MAE and root mean squared error (RMSE). Both are measures of forecasting error in VIX points. RMSE is more sensitive to large errors than MAE. I also looked at the % improvement in MAE over persistence as a measure of the extra value each model provided.

| Model | MAE | RMSE | MAE improvement vs. persistence |
|---|---:|---:|---:|
| Persistence | 2.506 | 4.133 | 0.0% |
| AR(10) | 2.435 | 4.053 | 2.8% |
| Gradient boosting | 2.423 | 4.080 | 3.3% |

*Table 1. Overall results for the 2020 to November 2026 test period.*

Although gradient boosting had the lowest average absolute error, AR(10) had the lowest RMSE. I was also interested to see whether the models performed differently depending on the volatility at the time of the forecast. When the VIX was below 20 gradient boosting outperformed persistence by 1.9%. When the VIX was 20 or above and below 30 that lead was 1.8%.

What struck me was the performance in the stressed markets. Of the 151 forecasts when the VIX was 30 or above, AR(10) beat persistence by 11.4% v 8.5% for gradient boosting. Not at all surprised that a simpler model would do better in that situation (fewer inputs would presumably be an advantage in a stressed market) but this study doesn't establish that as the reason for the difference.

![Actual VIX and five-day-ahead forecasts](../results/figures/02_test_actual_vs_forecast.png)

*Figure 2. Actual VIX and five day ahead forecasts, all aligned by target date.*

Having a look at the chart the models broadly track the actual VIX, they just seem to react to the big spikes in the VIX after the fact rather than anticipate them.

## 5. What Worked and What Didn’t

I think one of the more solid bits of the project was the process we had for training, tuning and testing the models. We used persistence as our baseline so we had something to compare the improvement against. The pipeline also records a dataset checksum and uses a fixed random seed. The AI agent log shows that two successive runs produced exactly the same result files. That makes the experiment very easy to reproduce.

Gradient boosting didn't outperform persistence in every part of the experiment. It in fact did worse than persistence in the validation period (2015-2019) with an MAE of 2.092 as opposed to 1.967 for persistence. AR(10) had an MAE of 1.934 over that period. That's one of the reasons I'm not at all convinced that the 3.3% improvement is a real forecasting advantage.

I didn't run any statistical significance test and the daily 5 day forecast windows do overlap so the errors aren't independent. The models also have a real problem with predicting sudden spikes in volatility. That's the very thing that would be important to me as it's precisely in those circumstances that I'd want better information to adjust my portfolio risk.

Another constraint is that the models are entirely dependent on historical VIX data from a single source. They make no use of any other market data at all (no S&P 500 returns, no macro data etc). I'm quite happy with the improvement for pedagogical/research purposes, though I haven't actually gone on to test whether using the forecasts would in fact lead to any improvement in investment performance.

## 6. What I Learned Working With an AI Coding Agent

What really struck me about working with Claude was just how quickly it could take my initial research proposal and turn it into a working ML pipeline. It did all the technical heavy lifting for me (data wrangling, model implementation, debugging my Python environment etc). My role was really just to steer the research, approve the methods and then assess the results.

One thing that became very clear throughout this project was that having a working model doesn't mean you actually understand how it works. That was very apparent when I was going through the README and attempting to explain the difference between persistence, autoregression and gradient boosting in my own words. I found I had to go back and relearn those concepts before I felt I could explain the methodology in any way that I was comfortable with. I also went back to the original AI generated README and reworked it with AI assistance in order to get a better sense of what the work actually was.

If I were to do another project like this I'd spend a lot more time getting to grips with each stage of the development before moving on to the next. I think AI coding agents are absolutely useful for the quick bit of research you can do, but their speed can be a bit of a trap in that you can very easily end up missing out on the learning. In the future I'd like to use them as a tool to augment my technical education rather than as a replacement for it.

## 7. Next Steps

If I go any further with this I'd compare the forecasts for horizons 2, 5 and 8 against persistence as the baseline at each horizon. I'd also be interested in whether using less historical data (i.e. less recent data) would actually improve performance. More data doesn't necessarily mean all of it is useful for forecasting the current state of the market. With a bit more work I'd like to see if I can get a 10% or more MAE improvement on the out of sample data and I'd also be keen to know whether that improvement is in fact statistically significant before we make any claims.
