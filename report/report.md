# Forecasting the VIX Five Trading Days Ahead

Cristian Calix | FIN 410: Data Mining and Machine Learning in Finance | Project 2 | Fall 2026

## 1. Summary

This project stemmed from my own practice of monitoring my own investments. The idea was to see whether we could use machine learning to get a better handle on what market volatility might look like in the run up to the following week. In particular I was interested in forecasting the VIX closing value 5 days out. Using 9,327 daily observations from Cboe we tested persistence, linear autoregression and gradient boosting. Gradient boosting came out with the lowest MAE during the test period, beating persistence by 3.3%. That's a useful result for research purposes I'd say, but not quite enough to establish a viable forecasting edge.

## 2. Data and Setup

The VIX (often referred to as the 'fear index') is a measure of the annualized expected volatility of the S&P 500 over the next roughly 30 calendar days. I was interested in how that index would evolve over the next five trading days. Again, these are two very different time frames. I was looking at the forecast for the future value of the VIX, not the direction of the stock market.

I went with Cboe on the basis of a recommendation from my AI assistant. Cboe also publish the VIX so I had the historical data from the source. The dataset was almost 37 years in duration (Jan 2 1990 to Nov 30 2026). The code takes the daily close, checks it (no duplicate dates, no missing values, no non-positive values) and then freezes it at the Nov 30 cut-off. As I haven't verified Cboe's redistribution rights I've opted to have the code download the data rather than include it in the repo.

I went through three time periods in sequence prior to looking at the results: training (1990 to 2014), validation (2015 to 2019) and testing (2020 to Nov 2026). The idea was that the model would learn from the historical data prior to being assessed on its performance in the later years. If you just randomly split the data you'd be introducing future information into the training set. The code also removes any rows where the target crosses either the training or validation boundary as a further attempt to prevent data leakage.

![Historical VIX and chronological data split](../results/figures/01_vix_history_split.png)

*Figure 1. VIX closing levels and the chronological split.*

## 3. Models and Methodology

Before we even get to the machine learning models we're going to be looking at, we needed a simple model to compare them against. The persistence model assumes that the VIX will be exactly the same five trading days from now as it is today. If the VIX closes at 25, the forecast is 25. It needs no training at all and so makes a very useful benchmark against which to judge whether the added complexity of the other models is in any way worthwhile.

The next model was linear autoregression. Rather than just looking at today's close, the AR(10) model uses linear regression on the last 10 daily closes (including today's close) to forecast the VIX five trading days out. I ran the five lag models (1, 2, 5, 10 and 21) and the 10 lag model produced the lowest validation error.

Gradient boosting works in a different way. It uses 20 features derived from historical VIX data (most of which are based on the recent closing values of the VIX, plus log changes, moving averages, differences from the moving averages and various measures of recent volatility). It builds up a series of decision trees, each one in turn attempting to reduce the errors of the previous one.

One key decision was to predict the change in the VIX rather than the level itself. Decision trees have a very hard time extrapolating beyond what they've seen in their training. The approach was to take today's closing value and add on the predicted change. That gives you a forecast that's based on today's market. If today's VIX is 25 and the predicted change is minus two, your forecast is 23.

I used the 2015 to 2019 validation period to compare out eight gradient boosting configurations. The one we settled on was 200 trees, a learning rate of 0.03 and a max tree depth of 2. Having selected those settings we then retrained the fitted models on the combined training and validation data. The final test period was of course held completely separate from that.

## 4. Findings

I looked at 1,766 forecasts using MAE and RMSE. Both of these are measures of forecasting error in VIX points. RMSE is a bit more sensitive to large errors than MAE. I also looked at the % improvement in MAE over persistence to get a sense of the additional value each model delivered.

| Model | MAE | RMSE | MAE improvement vs. persistence |
|---|---:|---:|---:|
| Persistence | 2.506 | 4.133 | 0.0% |
| AR(10) | 2.435 | **4.053** | 2.8% |
| Gradient boosting | **2.423** | 4.080 | **3.3%** |

*Table 1. Overall results for the 2020 to November 2026 test period.*

Although gradient boosting had the lowest average absolute error, AR(10) had the lowest RMSE. I was also interested in whether the models performed differently depending on the volatility at the time the forecast was being made. When the VIX was below 20 gradient boosting beat persistence by 1.9%. When the VIX was 20 or above and below 30 that improvement was 1.8%.

What jumped out at me was the performance in stressed markets. Of the 151 forecasts made when the VIX was 30 or above, AR(10) outperformed persistence by 11.4% as opposed to 8.5% for gradient boosting. Not at all surprised that a simpler model could do better in that scenario. I'd have thought having fewer inputs would be an advantage in a volatile market but this study doesn't prove that to be the reason for the difference.

![Actual VIX and five-day-ahead forecasts](../results/figures/02_test_actual_vs_forecast.png)

*Figure 2. Actual VIX and five-day-ahead forecasts aligned by target date.*

Looking at the chart the models pretty much track the actual VIX, they just tend to react to the big spikes after the fact rather than anticipate them.

## 5. What Worked and What Didn't

I think one of the more robust elements of the project was the clear process we had for training, tuning and testing the models. We used persistence as a baseline so we had something to compare the improvement against. The pipeline also records a dataset checksum and uses a fixed random seed. The AI agent log indicates that two consecutive runs produced identical result files. That makes the experiment very easy to reproduce. Gradient boosting didn't outperform in every part of the experiment. It in fact performed worse than persistence during the validation period from 2015 to 2019 (MAE 2.092 vs 1.967). AR(10) had an MAE of 1.934 during that period. It's one of the reasons I'm not entirely convinced that the 3.3% improvement is a real forecasting advantage.

I didn't do a statistical significance test and the daily 5-day forecasts do overlap so the errors aren't independent. The models also have a very poor track record of forecasting the sudden spikes in volatility. That's the sort of thing that would be important to me as it's the very conditions under which I'd want to have better information to be able to adjust my portfolio risk.

Another constraint is that the models are entirely reliant on historical VIX data from a single source. They make no use of any other market data such as S&P 500 returns or macroeconomic variables. I'm fairly happy with the improvement for educational and research purposes, though I haven't actually tested whether using the forecasts would in any way improve investment performance.

## 6. What I Learned Working With an AI Coding Agent

What struck me most about working with Claude was just how fast it could take my initial research proposal and turn it into a working ML pipeline. It did all the technical heavy lifting for me (data wrangling, model implementation, debugging my Python environment etc). My role was essentially just to be the guide through the research, to approve the methods and to assess the results.

One thing that became very clear during this project was that having a working model doesn't mean you understand how it works. This was particularly evident when I was going through the README and attempting to explain the difference between persistence, autoregression and gradient boosting in my own words. I found that I had to go back and reread these concepts before I could explain the methodology in a way I was comfortable with. I also went back to the original AI-generated README and reworked it better to reflect my understanding and interpretation of the work.

If I were to do another project like this I'd spend a lot more time getting to grips with each stage of the development before moving on to the next. I think AI coding agents are absolutely fantastic for doing the research bit quickly, but their speed can also be a bit of a trap, as you can easily end up missing out on the learning. In the future, I'd like to use them in a way that enhances my technical education rather than just replacing it.

## 7. Next Steps

If I were to go any further with this I'd do a comparison of the forecasts 2, 5 and 8 to 10 trading days out with persistence as the baseline at each horizon. I'd also be interested in seeing whether using less of the historical data (i.e. using fewer years of the more recent data) would in fact improve the model. More data doesn't necessarily mean all of it is useful for forecasting the current state of the market. With further work I'd like to see if I can get a 10% or more MAE improvement on out of sample data. I'd also want to test whether that improvement is statistically significant before I go any further.
