# Expected Shortfall Forecasting with Low-Frequency Market-State Information: Evidence from the U.S. Equity Market

Ing. Aleksandr Shabanov  
Prague University of Economics and Business  
Faculty of Finance and Accounting  
Department of Banking and Insurance  
June 2026

## Abstract

This paper studies whether low-frequency market-state variables improve Expected Shortfall forecasting for U.S. equity returns. Using daily S&P 500 data, the analysis compares historical simulation with conditional models based on realised volatility, VIX, lagged weekly VIX, and the Treasury yield-curve slope. The results show that conditioning on current market information improves tail-risk forecasts relative to historical simulation, especially because backward-looking models react slowly when volatility changes. However, the additional contribution of low-frequency variables is limited once daily VIX is already included. The findings therefore suggest that Expected Shortfall forecasting benefits from conditional volatility information, but they provide only modest support for the view that weekly and monthly market-state variables add forecasting power beyond standard daily risk indicators.

**Keywords:** Expected Shortfall; Value at Risk; market risk; tail risk; S&P 500; VIX; quantile regression; risk forecasting.

## 1 Introduction

Market risk is usually discussed as a question of how much a portfolio can lose over a given horizon. In normal periods this may look like a technical forecasting problem, but in stressed markets it becomes more complicated. A large price movement can lead to margin calls, liquidity pressure, funding problems and forced sales. For this reason, financial institutions need risk measures that do not only ask whether a loss threshold is crossed, but also how severe losses may become once the tail of the distribution is reached.

This is where Expected Shortfall (ES) becomes important. Value at Risk (VaR) is still useful because it gives a clear loss threshold for a chosen probability level. However, VaR says little about what happens beyond that threshold. ES is more informative in this respect because it measures the average loss in the tail. This makes it especially relevant for capital planning and stress periods, where the size of extreme losses matters more than the simple number of exceptions. The Basel market-risk framework also reflects this shift by placing ES at the centre of the internal-models approach (Basel Committee on Banking Supervision, 2019).

Recent episodes show why the information used in a risk model matters. The market stress of March 2020 demonstrated that even very liquid markets can become fragile when many investors need liquidity at the same time. The UK gilt crisis in 2022 showed how leverage and collateral calls can amplify a movement in yields. These cases are different, but they have a common message: risk forecasts should react to the state of the market, not only to the unconditional history of returns.

This paper applies this idea to the U.S. equity market. I focus on one-day-ahead Expected Shortfall forecasts for daily S&P 500 returns. The main question is whether information that moves more slowly than daily returns can improve tail-risk forecasts. I use historical simulation as a basic benchmark and then compare it with conditional models that include recent realised volatility, daily VIX, lagged weekly VIX and the monthly Treasury yield-curve slope.

The purpose is not to build a very complex model of financial stress. Instead, the paper uses a relatively simple empirical design to test whether observable market-state variables help a risk model react more quickly to changing conditions. This is important because historical simulation is easy to understand and still widely used, but it can react slowly when market volatility changes suddenly.

The empirical comparison is made in two steps. First, the low-frequency-state model is compared with historical simulation. This shows whether adding market-state information improves on a traditional backward-looking approach. Second, the model is compared with a stronger daily benchmark that already includes realised volatility and daily VIX. This second comparison is more demanding, because it asks whether weekly and monthly variables add anything beyond standard daily risk indicators.

The contribution of the paper is therefore limited but clear. It does not claim that low-frequency variables always improve Expected Shortfall forecasting. Rather, it examines when they are useful, against which benchmarks they are useful, and how strong the improvement is in practice. The results show that conditional information matters for tail-risk forecasting, but also that the additional role of low-frequency variables becomes smaller once daily implied volatility is already included.

## 2 Background

The starting point of this paper is the difference between Value at Risk and Expected Shortfall. VaR is still widely used because it is easy to understand and easy to test. It tells us the loss threshold that should only be exceeded with a given probability. For example, a 2.5% VaR gives the return level below which losses should fall in only 2.5% of cases. The problem is that VaR does not say much about the size of losses after this threshold has been crossed. This is important in market risk, because the largest losses are exactly the cases that matter most for capital and liquidity management.

Expected Shortfall addresses this weakness more directly. Instead of only identifying the tail threshold, ES measures the average loss inside the tail. This makes it more suitable when the focus is not only on how often extreme losses occur, but also on how large they are. This idea is consistent with the literature on coherent risk measures, where risk measures are expected to behave sensibly under diversification and portfolio aggregation (Artzner et al., 1999). Acerbi and Tasche (2002) also show why ES is a natural alternative to VaR when tail-loss severity is important.

However, ES also creates a practical problem. VaR can be backtested by counting exceptions, while ES cannot be validated in such a direct way. If a VaR model is correct, the number of exceptions should be close to the chosen probability level. For ES, there is no equally simple sequence of exceptions. This is why recent literature pays attention to ES backtesting and joint VaR/ES evaluation. Bayer and Dimitriadis (2022) develop regression-based ES backtests, and Barendse, Kole and van Dijk (2023) show that estimation error can affect the reliability of VaR and ES backtesting. In this paper, forecast accuracy is evaluated mainly through the joint scoring approach of Fissler and Ziegel (2016), where VaR and ES are assessed together. This approach is also used in dynamic VaR/ES forecasting models such as Patton, Ziegel and Chen (2019).

The next question is how VaR and ES should be forecasted. A simple historical simulation model uses the past distribution of returns and assumes that this distribution is informative for the next day. This has the advantage of transparency, but it may react slowly when market conditions change. Conditional models try to solve this problem by allowing risk forecasts to depend on current information. Engle and Manganelli (2004), for example, develop the CAViaR framework, where VaR is modelled directly as a conditional quantile. This is useful because tail risk is not constant over time. It changes with volatility, market stress and investor expectations.

This paper follows the same general logic but keeps the empirical model relatively simple. The VaR component is estimated using quantile regression. Expected Shortfall is then estimated from the behaviour of returns in the fitted tail. The model includes recent realised volatility and daily VIX, because these variables capture short-term market risk and implied volatility. The paper then adds two slower-moving variables: lagged weekly VIX and the monthly Treasury yield-curve slope. Weekly VIX may capture a more persistent volatility state, while the yield-curve slope may reflect broader financial and macroeconomic conditions.

The idea is related to the mixed-frequency forecasting literature. Candila, Gallo and Petrella (2023) show that mixed-frequency quantile regressions can be used for VaR and ES forecasting, and Li et al. (2025) extend this type of approach with penalised quantile regressions. The present paper uses a simpler version of this intuition. It does not estimate a complex MIDAS model. Instead, it asks whether a small number of transparent weekly and monthly state variables improve ES forecasts in a practical setting.

The literature therefore suggests a cautious expectation. Conditional information should improve forecasts compared with historical simulation, especially when volatility changes quickly. At the same time, it is less clear whether weekly and monthly variables add much once daily VIX and realised volatility are already included. This is why the empirical part of the paper compares the low-frequency-state model both with historical simulation and with a stronger daily conditional benchmark.

## 3 Data and Method

The empirical analysis uses daily market data from Yahoo Finance. The data are downloaded with the `yfinance` package. The main series is the S&P 500 index, which is used to calculate daily equity returns. I also use the VIX index as a measure of implied volatility, the 10-year Treasury yield, and the 13-week Treasury bill yield. The Treasury variables are used to construct a simple yield-curve slope. The raw sample starts in January 2000 and ends in June 2026. After constructing lags and rolling variables, the usable model sample starts in March 2000. The out-of-sample forecasting period begins in February 2005, because the first 1,250 trading days are used as the initial estimation window.

The dependent variable is the daily continuously compounded S&P 500 return:

`r_t = 100 ln(P_t/P_(t-1))`

Returns are measured in percent. Since the paper studies the left tail of the return distribution, losses are represented by negative returns. The analysis focuses on the 2.5% tail. In this setting, VaR is the conditional return threshold that should be crossed only rarely, while ES is the average return conditional on being below that threshold:

`VaR_(alpha,t) = inf{x : F_t(x) >= alpha}`

`ES_(alpha,t) = E_t[r_t | r_t <= VaR_(alpha,t)]`

The forecasting exercise compares several models. The first benchmark is historical simulation. In this model, VaR is calculated as the empirical 2.5% quantile of the previous 1,250 daily returns, and ES is calculated as the average return below this quantile. This approach is simple and transparent, but it can react slowly when volatility changes. The second benchmark is an EWMA-normal model with a decay factor of 0.94. This model reacts more quickly to recent volatility, but it relies on a normal distribution assumption.

The main part of the analysis uses conditional quantile and ES regressions. The daily benchmark includes lagged return, 21-day realised volatility, and lagged daily VIX. The low-frequency-state model adds two slower-moving variables: lagged weekly VIX and lagged monthly Treasury slope. The full predictor vector can be written as:

`x_(t-1)^LF = (1, r_(t-1), RV_(21,t-1), VIX_(t-1), VIXW_(t-1), SLOPEM_(t-1))`

Here, VIXW is the previous week's average VIX, and SLOPEM is the previous month's average difference between the 10-year Treasury yield and the 13-week Treasury bill yield. The slope is calculated directly as the 10-year yield minus the 13-week yield. These variables are meant to capture market conditions that may move more slowly than daily returns and daily volatility.

Care is taken to avoid look-ahead bias. All predictors are aligned to the S&P 500 trading calendar. Missing VIX and yield observations are forward-filled only after the relevant lagged or lower-frequency variables have been constructed. Weekly and monthly variables are shifted by one full period before they are used in daily forecasts. This means that the forecast for a given day uses only information that would have been available at the time. Within each rolling estimation window, predictors are standardised using only the mean and standard deviation from that window.

**Table 1. Variables and transformations**

| Variable | Construction | Timing |
|---|---|---|
| S&P 500 return | 100 * log price difference | Daily target variable |
| Lagged return | r_(t-1) | Daily predictor |
| Realised volatility | Rolling 21-day standard deviation of returns | Lagged one day |
| Daily VIX | CBOE VIX close | Lagged one day |
| Weekly VIX | Average VIX over previous calendar week | Shifted by one week, then carried daily |
| Treasury slope | 10-year yield minus 13-week yield | Previous monthly average, then carried daily |

Source: author calculation from Yahoo Finance data.

The models are estimated in rolling windows of 1,250 trading days. Quantile-regression models are re-estimated every 21 trading days, which roughly corresponds to one trading month. This reduces computation time and avoids excessive parameter instability in a small-tail setting. With a 2.5% tail probability, each estimation window contains only around 31 expected tail observations. For this reason, ES is estimated with a tail equation when there are enough tail observations; otherwise, the model uses the average fitted tail gap. The implementation also enforces the logical condition that ES must be below or equal to VaR under the return convention used in the paper.

Forecast accuracy is evaluated with a joint VaR/ES score proposed by Fissler and Ziegel. Lower values of the score indicate better forecasts. The paper also compares forecast losses using Diebold-Mariano tests with Newey-West standard errors. Finally, VaR calibration is checked with unconditional and conditional coverage tests. These tests are useful because a model can have a good average score but still produce too many or too few VaR exceptions.

The empirical test is organised around two main comparisons. First, the low-frequency-state model is compared with historical simulation. This comparison shows whether conditional market information improves on a traditional backward-looking benchmark. Second, the same model is compared with a daily conditional benchmark that already includes realised volatility and daily VIX. This second comparison is stricter, because it asks whether weekly and monthly variables add information beyond standard daily risk indicators.

To support reproducibility, the empirical workflow is prepared as a separate replication package. The package contains the Python script, the list of required packages, the generated tables and figures, and the manuscript draft. The script downloads the market data from Yahoo Finance, constructs the variables, estimates the models, and writes the outputs to the `results` folder. The workflow can be reproduced from the repository root with the following command:

`python -u src/market_risk_es_analysis.py --refresh`

The replication package is intended to be published as a GitHub repository under the name `expected-shortfall-reproducibility-package`. After publication, the final repository link should be added to the paper. The reference run was produced using Python 3.13.7, numpy 2.3.3, pandas 2.3.2, statsmodels 0.14.6, and yfinance 1.3.0.

## 4 Results

The empirical results are best read as a comparison between two types of models. The first type is backward-looking and mainly relies on the past distribution of returns. Historical simulation belongs to this group. The second type is conditional: it allows the risk forecast to move with current market information, especially realised volatility and VIX. The main question is whether adding slower-moving weekly and monthly state variables improves this conditional forecast.

The first visual result is straightforward. Historical simulation produces a relatively step-like Expected Shortfall forecast because it is based on the empirical tail of a rolling window. It changes only when enough new observations enter the window or old observations leave it. The conditional models move more smoothly and react more quickly during stress periods. This difference is visible around the global financial crisis, the Covid-19 shock in March 2020, and the later period of higher volatility. In these episodes, a purely historical distribution is slow to adjust, while VIX-based models respond more directly to the change in market conditions.

![Expected Shortfall forecasts](figures/es_forecasts_sp500.png)

**Figure 1. One-day Expected Shortfall forecasts for S&P 500 returns.** Source: author calculation from Yahoo Finance data.

Table 2 gives the main numerical comparison, but it is important not to overread small differences between similar conditional models. The historical simulation benchmark has the weakest average joint VaR/ES score. The EWMA-normal model improves on historical simulation, but it produces too many VaR exceptions, which suggests that the normality assumption is not adequate in the left tail. The daily quantile-regression model without VIX already performs better, and the inclusion of daily VIX produces a much larger improvement. This is one of the main messages of the results: implied volatility contains useful information for short-horizon tail-risk forecasting.

**Table 2. Main forecast comparison**

| Model | Mean FZ score | VaR exception rate | Interpretation |
|---|---:|---:|---|
| Historical simulation | 1.447 | 2.87% | Transparent, but slow to react |
| EWMA-normal | 1.181 | 4.31% | More responsive, but too many exceptions |
| Daily QR without VIX | 1.087 | 2.44% | Better calibrated daily model |
| Daily QR with VIX | 0.993 | 2.89% | Strong daily conditional benchmark |
| Daily QR + weekly VIX | 0.983 | 2.93% | Best average score in the ablation |
| Full low-frequency-state model | 0.990 | 3.04% | Better than weak benchmarks, but not clearly better than daily VIX |

Source: author calculation from Yahoo Finance data.

The full low-frequency-state model clearly improves on historical simulation. The mean Fissler-Ziegel score falls from 1.447 for historical simulation to 0.990 for the full model. The Diebold-Mariano test confirms that this difference is statistically significant. This result is also economically intuitive. A model that uses recent volatility and VIX should react faster to stress than a model based only on the empirical distribution of the previous 1,250 returns. In this sense, the results support the use of conditional information in Expected Shortfall forecasting.

The more demanding comparison is with the daily model that already includes realised volatility and daily VIX. Here the result is much weaker. The full low-frequency-state model has a slightly lower average score than the daily VIX benchmark, but the difference is very small and statistically insignificant. This means that the paper should not claim that weekly and monthly variables generally improve ES forecasting. A more accurate interpretation is that most of the improvement comes from moving away from historical simulation and from including VIX-based information. Once daily VIX is already in the model, the additional contribution of lower-frequency variables becomes limited.

The ablation result strengthens this interpretation. The model with lagged weekly VIX has the best average score among the reported specifications, but the full model is not the best-performing version. Adding the monthly Treasury slope does not improve the result in a robust way. This does not mean that macro-financial conditions are irrelevant for market risk. It only means that this particular slope variable, used in this simple rolling quantile-regression framework, does not add much beyond volatility information.

The cumulative score difference in Figure 2 shows the same pattern over time. The full model builds a clear advantage over historical simulation, especially around periods of market stress. Against the daily VIX benchmark, however, the line is much flatter. The advantage is not persistent enough to support a strong claim that low-frequency variables dominate the daily conditional model. This is useful because it prevents the empirical conclusion from becoming too broad.

![Cumulative score advantage](figures/cumulative_fz_advantage.png)

**Figure 2. Cumulative FZ score advantage of the full low-frequency-state model.** Source: author calculation from Yahoo Finance data.

The VaR coverage results add an important qualification. The full low-frequency-state model has an exception rate of 3.04%, compared with the nominal 2.5% level. The unconditional coverage test rejects correct coverage for this model. In practical terms, this means that even though the model performs well according to the average joint VaR/ES score, it still produces too many VaR exceptions. A risk manager would therefore not use the model without further calibration or a conservative adjustment.

Robustness checks do not change the main conclusion. The full model remains significantly better than historical simulation when the Newey-West lag length is changed. It also performs better than historical simulation across the main subperiods of the sample. However, it does not significantly outperform the daily VIX benchmark in the full sample or in the subperiod checks. Excluding March 2020 also leaves the interpretation unchanged. The model is not driven only by one crisis month, but its advantage is still mainly an advantage over weaker benchmarks.

Taken together, the results suggest that conditional information is important for Expected Shortfall forecasting. Historical simulation performs worse mainly because it reacts slowly when market conditions change. Models that include realised volatility and VIX are more responsive, especially during stress periods, and this explains most of the improvement in forecast accuracy.

At the same time, the evidence for low-frequency variables is more limited. The full low-frequency-state model improves strongly on historical simulation, but it does not clearly outperform the daily conditional benchmark that already includes realised volatility and daily VIX. This means that the main contribution of the model comes from conditioning on market volatility rather than from the monthly yield-curve variable. Weekly VIX may contain some useful persistent volatility information, but the results do not support a broad claim that mixed-frequency variables always improve Expected Shortfall forecasts.

The empirical findings should also be read with the limits of the analysis in mind. The S&P 500 is a broad equity index rather than a bank trading-book portfolio, and the variables used here are market proxies rather than direct measures of funding liquidity, margin pressure or dealer balance-sheet constraints. Future research could extend the analysis by using more direct liquidity variables, comparing the model with GARCH-type or filtered historical simulation benchmarks, and applying more formal ES backtesting procedures.

## 5 Conclusion

This paper examined whether low-frequency market-state variables can improve one-day-ahead Expected Shortfall forecasting for U.S. equity returns. The motivation was that tail risk is unlikely to depend only on the recent history of returns. In stressed markets, volatility, risk appetite and broader financial conditions can change quickly, and risk models should be able to react to these changes.

The empirical results show that conditional information is useful. Models that include realised volatility and VIX produce more responsive forecasts than historical simulation and perform better according to the joint VaR/ES scoring approach. This confirms the weakness of purely backward-looking risk measures: they are transparent and easy to implement, but they adjust slowly when volatility regimes change.

At the same time, the evidence for low-frequency variables is more limited. The full low-frequency-state model improves strongly on historical simulation and on weaker conditional benchmarks, but it does not clearly outperform the daily model that already includes realised volatility and daily VIX. This suggests that most of the forecasting gain comes from conditioning on current market volatility, especially VIX, rather than from the monthly Treasury slope or the full mixed-frequency specification.

The results also point to an important practical limitation. Although the full model performs well in terms of the average joint VaR/ES score, its VaR exception rate is higher than the nominal 2.5% level. This means that the model would need further calibration before it could be used as an operational risk-management tool. In its current form, it is more useful as evidence on forecasting performance than as a ready-to-use internal risk model.

The main conclusion is therefore cautious. Low-frequency market-state information can help when the benchmark is historical simulation or another weakly conditioned model. However, once daily implied volatility is already included, the additional value of weekly and monthly variables becomes modest. For market-risk management, the results support the use of conditional ES models, but they also show that adding more state variables does not automatically lead to better or better-calibrated tail-risk forecasts.

## References

ACERBI, Carlo; TASCHE, Dirk. 2002. Expected Shortfall: A Natural Coherent Alternative to Value at Risk. *Economic Notes*. 31(2), 379-388. DOI: 10.1111/1468-0300.00091.

ARTZNER, Philippe; DELBAEN, Freddy; EBER, Jean-Marc; HEATH, David. 1999. Coherent Measures of Risk. *Mathematical Finance*. 9(3), 203-228. DOI: 10.1111/1467-9965.00068.

BARENDSE, Sander; KOLE, Erik; VAN DIJK, Dick. 2023. Backtesting Value-at-Risk and Expected Shortfall in the Presence of Estimation Error. *Journal of Financial Econometrics*. 21(2), 528-568. DOI: 10.1093/jjfinec/nbab008. Available from: https://academic.oup.com/jfec/article/21/2/528/6272921. [Accessed: 11 June 2026].

BASEL COMMITTEE ON BANKING SUPERVISION. 2019. *Minimum capital requirements for market risk*. Basel: Bank for International Settlements. Available from: https://www.bis.org/bcbs/publ/d457.htm. [Accessed: 11 June 2026].

BAYER, Sebastian; DIMITRIADIS, Timo. 2022. Regression-Based Expected Shortfall Backtesting. *Journal of Financial Econometrics*. 20(3), 437-471. DOI: 10.1093/jjfinec/nbaa013. Available from: https://academic.oup.com/jfec/article/20/3/437/5912157. [Accessed: 11 June 2026].

CANDILA, Vincenzo; GALLO, Giampiero M.; PETRELLA, Lea. 2023. Mixed-frequency quantile regressions to forecast value-at-risk and expected shortfall. *Annals of Operations Research*. Published online 17 May 2023. DOI: 10.1007/s10479-023-05370-x. Available from: https://link.springer.com/article/10.1007/s10479-023-05370-x. [Accessed: 11 June 2026].

ECB BANKING SUPERVISION. 2025. *Supervisory priorities 2026-28*. Frankfurt am Main: European Central Bank. Available from: https://www.bankingsupervision.europa.eu/framework/priorities/html/ssm.supervisory_priorities202511.en.html. [Accessed: 11 June 2026].

ENGLE, Robert F.; MANGANELLI, Simone. 2004. CAViaR: Conditional Autoregressive Value at Risk by Regression Quantiles. *Journal of Business and Economic Statistics*. 22(4), 367-381. DOI: 10.1198/073500104000000370.

EUROPEAN COMMISSION. 2025. *Commission proposes to postpone by one additional year the market risk prudential requirements under Basel III*. Brussels: European Commission. Available from: https://finance.ec.europa.eu/news/commission-proposes-postpone-one-additional-year-market-risk-prudential-requirements-under-basel-iii-2025-06-12_en. [Accessed: 11 June 2026].

FINANCIAL STABILITY BOARD. 2026. *Vulnerabilities in Government Bond-backed Repo Markets*. Basel: Financial Stability Board. Available from: https://www.fsb.org/2026/02/vulnerabilities-in-government-bond-backed-repo-markets/. [Accessed: 11 June 2026].

FISSLER, Tobias; ZIEGEL, Johanna F. 2016. Higher order elicitability and Osband's principle. *The Annals of Statistics*. 44(4), 1680-1707. DOI: 10.1214/16-AOS1439. Available from: https://projecteuclid.org/journals/annals-of-statistics/volume-44/issue-4/Higher-order-elicitability-and-Osbands-principle/10.1214/16-AOS1439.full. [Accessed: 11 June 2026].

GARCIA PASCUAL, Antonio I.; PIONTEK, Thomas; VEYRUNE, Romain M.; WU, Jason J. 2025. *Addressing Market Dysfunction and Liquidity Stresses in Nonbank Financial Intermediaries*. Global Financial Stability Notes, 2025(004). Washington, DC: International Monetary Fund. DOI: 10.5089/9798229025348.065. Available from: https://www.imf.org/en/Publications/global-financial-stability-notes/Issues/2025/09/23/Addressing-Market-Dysfunction-and-Liquidity-Stresses-in-Nonbank-Financial-Intermediaries-570543. [Accessed: 11 June 2026].

LI, Liang; LI, Dong; LIU, Lei; TANG, Lixin. 2025. Forecasting Value-at-Risk and Expected Shortfall using penalized quantile regressions with mixed-frequency data. *The North American Journal of Economics and Finance*. 80, 102466. DOI: 10.1016/j.najef.2025.102466. Available from: https://www.sciencedirect.com/science/article/abs/pii/S1062940825001068. [Accessed: 11 June 2026].

MARKETS COMMITTEE. 2022. *Market dysfunction and central bank tools*. Basel: Bank for International Settlements. Available from: https://www.bis.org/publ/mc_insights.htm. [Accessed: 11 June 2026].

PATTON, Andrew J.; ZIEGEL, Johanna F.; CHEN, Rui. 2019. Dynamic Semiparametric Models for Expected Shortfall (and Value-at-Risk). *Journal of Econometrics*. 211(2), 388-413. DOI: 10.1016/j.jeconom.2018.10.008.

PINTER, Gabor. 2023. *An anatomy of the 2022 gilt market crisis*. Staff Working Paper No. 1019. London: Bank of England. Available from: https://www.bankofengland.co.uk/working-paper/2023/an-anatomy-of-the-2022-gilt-market-crisis. [Accessed: 11 June 2026].

VISSING-JORGENSEN, Annette. 2021. *The Treasury market in spring 2020 and the response of the Federal Reserve*. BIS Working Papers No. 966. Basel: Bank for International Settlements. Available from: https://www.bis.org/publ/work966.htm. [Accessed: 11 June 2026].

YAHOO FINANCE. 2026a. *S&P 500 (^GSPC) historical data*. Available from: https://finance.yahoo.com/quote/%5EGSPC/history/. [Accessed through yfinance: 11 June 2026].

YAHOO FINANCE. 2026b. *CBOE Volatility Index (^VIX) historical data*. Available from: https://finance.yahoo.com/quote/%5EVIX/. [Accessed through yfinance: 11 June 2026].

YAHOO FINANCE. 2026c. *CBOE Interest Rate 10 Year T No (^TNX) historical data*. Available from: https://finance.yahoo.com/quote/%5ETNX/. [Accessed through yfinance: 11 June 2026].

YAHOO FINANCE. 2026d. *13 Week Treasury Bill (^IRX) historical data*. Available from: https://finance.yahoo.com/quote/%5EIRX/. [Accessed through yfinance: 11 June 2026].
