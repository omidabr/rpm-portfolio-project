# Building and assessing a diversified portfolio

Omid Abolahrari\
University of Padova · Risk and Portfolio Management\
November 2026

## 1. Introduction

An investor who wants a diversified portfolio faces a practical choice. One option is to spread the money evenly across the assets. The other is to let an optimizer choose the weights from past data, which promises a better trade-off between risk and return but relies on estimates that may be wrong. This project builds a portfolio of six stocks and a US Treasury bond fund with distinct economic roles, assesses its risk, return, diversification and market exposure, and asks whether optimized weights would improve on the starting allocation. That allocation is equal weight (EW), with one-seventh of the money in each asset.

I first describe the data and measure historical returns, volatility and diversification. I then estimate each asset's market exposure and required return with the capital asset pricing model, and compute optimized portfolios. Sensitivity checks and a test on a later period show how far the optimized weights can be trusted. Finally, I explain how an investor can set the overall level of risk by combining the chosen portfolio with Treasury bills.

In short, EW diversified well and had a market beta of 0.71. Optimization raised the fitted Sharpe ratio, but its weights changed a lot with small changes in the estimated means and did worse than EW in the later period. I therefore keep EW as the risky portfolio.

## 2. Data

### 2.1. Assets and their roles

The assets cover six equity sectors, government bonds and issuers from the US, Europe and Japan. Selection criteria were liquidity, a long dividend-adjusted price history and distinct economic roles. I favored established listings without disruptive spin-offs or listing changes. Tables and figures identify the holdings by their stock tickers.

Microsoft (MSFT) supplies technology and growth exposure. Colgate (CL) adds consumer staples: demand for everyday products gives a reason to expect less sensitivity to the economic cycle. Exxon Mobil (XOM) adds energy exposure, with earnings linked to oil prices. These three US companies represent different sources of business risk.

Intesa (ISP) adds an Italian bank. Bank earnings depend on interest rates and the euro-area credit cycle, so I expected it to be cyclical and sensitive to the market. Novo Nordisk (NVO) adds Danish health care through a US-listed American depositary receipt (ADR). Demand for medicines follows the business cycle only loosely, and its leading position in diabetes drugs gives it a growth story of its own, so its risk should depend more on company news than on the market. Toyota (TM), also held through an ADR, adds Japanese manufacturing and the vehicle cycle. These firms sell worldwide, so their home region is only a rough guide to their risk.

The iShares 7–10 Year Treasury Bond ETF (IEF), called the Treasury bond fund below, adds government bonds and interest-rate exposure. Its role is to diversify the stock holdings. Treasuries have often risen when stocks fell, because investors move to safer assets in bad times. Its price falls when yields rise, so it carries interest-rate risk even though its default risk is low.

### 2.2. Sources and acquisition

The sample contains 120 monthly returns from October 2016 to September 2026, constructed from 121 month-end prices beginning in September 2016. I obtained daily Yahoo Finance prices using yfinance and selected the last trading day of each month. The monthly dataset has no missing returns.

I used adjusted closing prices, which account for dividends and share splits and treat dividends as reinvested. I checked that each dividend of Colgate, Intesa and the Treasury bond fund matched the step in its adjusted price. No daily price move pointed to an unadjusted share split, and no monthly return exceeded 40% in absolute value.

All returns are measured in USD. Novo Nordisk and Toyota enter directly through their dollar-denominated ADR prices. Intesa's Milan adjusted price in euros is multiplied by EUR/USD, quoted as dollars per euro, at each month-end. Its dollar return therefore includes both the share-price change and the exchange-rate movement.

ACWI, the iShares MSCI All Country World ETF, is the main market proxy. Its global equity coverage fits a universe spanning three regions, and its adjusted-price returns include dividends. SPY, which follows the S&P 500, provides a US-market comparison. ACWI is a practical stand-in for the theoretical market portfolio, which would include every investment in the economy.

The risk-free data come from FRED. I use its three-month Treasury bill series, TB3MS, for historical excess returns and Sharpe ratios. Because all returns are in dollars, the matching risk-free asset is the dollar Treasury bill, or T-bill. The separate CAPM required-return calculation uses the September 2026 monthly average of the ten-year Treasury yield, from GS10.

### 2.3. A first view of the data

In Figure 1, moving right means greater volatility, measured by standard deviation (SD); moving up means a higher historical mean. Microsoft has the highest mean, while Intesa and Novo Nordisk are the most volatile. Colgate is the least volatile stock, and EW's position shows that a portfolio can be less volatile than its individual stocks.

![](fig1_risk_return.png){width="13cm"}

**Figure 1. Historical risk and return.** USD monthly simple returns, October 2016–September 2026, 120 observations. Axes show annualized percentages; means are arithmetic. The dashed line is the average T-bill rate and the low purple point is the Treasury bond fund. See Table A1 for statistics. *Source:* Yahoo Finance and FRED; author's calculations.

## 3. Methodology

### 3.1. Returns, risk and diversification

For adjusted price P(i,t), the monthly simple return is

$$R_{i,t}=\frac{P^{adj}_{i,t}}{P^{adj}_{i,t-1}}-1.$$

I annualize the monthly arithmetic mean by multiplying by 12 and the monthly standard deviation by √12. The annual covariance matrix is 12 times the monthly sample covariance matrix. Sample variances and covariances use the divisor T − 1, where T is the number of observations.

I measure the uncertainty of each annualized mean with a 95% confidence interval (CI) equal to the annualized mean plus or minus twice its standard error (SE). For this ten-year sample, SE = σ(annual)/√10.

For historical excess returns, I convert the same month's quoted T-bill rate to a monthly decimal as rf,t = TB3MSt/(100 × 12) and subtract it from the asset or market return. Sharpe ratios use the annualized mean return minus the relevant period's annualized average T-bill rate, divided by annualized return volatility.

A portfolio weight is the fraction of capital allocated to an asset. If wᵢ is asset i's weight and μᵢ is its expected return, the portfolio's expected return is a weighted average:

$$E[R_P]=\sum_{i=1}^{N}w_i\mu_i=w'\mu,\qquad \sum_{i=1}^{N}w_i=1.$$

Risk also depends on how the assets move together. The general portfolio variance is

$$\sigma_P^2=\sum_{i=1}^{N}w_i^2\sigma_i^2
+2\sum_{i<j}w_iw_j\operatorname{Cov}(R_i,R_j)=w'\Sigma w.$$

The first term adds up each asset's own variance. The second adds up the covariances, which measure how pairs of assets move together, and each pair counts twice. When assets do not move perfectly together, some of their ups and downs cancel, so the portfolio is less volatile than its parts.

For equal weights, substituting wᵢ = 1/N gives

$$\sigma_{EW}^2=\frac{1}{N}\times\text{average variance}
+\left(1-\frac{1}{N}\right)\times\text{average covariance}.$$

The average variance is taken over the seven assets and the average covariance over the 21 distinct pairs. Adding assets shrinks the first term, but the second stays, so the average covariance sets a floor on how far diversification can reduce risk.

I also compare EW's volatility with the average volatility of its assets, and with all 127 equal-weight subsets of the seven holdings, to see how risk falls as holdings are added. To see which holdings contribute most to risk, I use

$$\sigma_P=\sum_i w_i\sigma_i\operatorname{Corr}(R_i,R_P).$$

Each term is that asset's contribution to portfolio standard deviation. Dividing it by σP gives its percentage share. A volatile asset that moves closely with the portfolio can contribute much more risk than another holding with the same capital weight.

### 3.2. Market exposure and three return measures

The capital asset pricing model (CAPM; Berk and DeMarzo, 2024, ch. 11) links required return to exposure to market risk. I estimate that exposure for each asset and EW by fitting monthly excess-return regressions using ordinary least squares:

$$R_{i,t}-r_{f,t}=\alpha_i+\beta_i(R_{ACWI,t}-r_{f,t})+\varepsilon_{i,t}.$$

Beta is the slope of the fitted relationship. It measures how strongly an asset's excess return moves with the market's excess return. Alpha is the average return gap remaining after allowing for that market link. The 95% confidence intervals for beta were calculated using the t distribution with 118 degrees of freedom. Alpha is estimated from monthly returns and then annualized by being multiplied by 12. I repeat the regression against SPY to check how the benchmark affects beta.

The regression's R-squared (R²) measures the share of excess-return variation explained by the fitted market relationship. Residual standard deviation measures the variation left unexplained. Comparing these measures for single assets and EW helps show whether combining holdings reduces firm-specific risk.

The essay uses three return measures with different purposes. The historical mean is the average of the returns actually observed. The historical CAPM benchmark asks what return corresponds to an asset's beta when the market premium is measured over that same sample:

$$\widehat E_{CAPM,in}[R_i]=\bar r_f+\hat\beta_i(\bar R_{ACWI}-\bar r_f).$$

Here the bars denote annualized sample averages. The historical market premium is the amount ACWI earned above the risk-free rate. The difference between an asset's historical mean and this CAPM benchmark is its annualized alpha.

The CAPM required return is the return investors should demand from now on for bearing an asset's market risk. It uses the same formula with two different inputs: the ten-year Treasury yield in place of the risk-free rate, and an assumed market premium in place of the historical one:

$$r_i^{req}=GS10_{Sep\,2026}+\hat\beta_i\times5\%.$$

I use the September 2026 average ten-year Treasury yield of 4.99% and assume a market premium of 5% over it. There is no standard rule for these two inputs. Practitioner estimates of the premium are stated over a long-term government bond yield, because a required return is used to value long-lived cash flows (Damodaran, 2026; Kroll, 2026). The historical premium of 10.4% in Table 1 is a poor forecast, because its standard error of about 4.6 percentage points means the data are consistent with almost any premium between 1% and 20%. Published estimates are far lower than 10.4%: Damodaran's implied premium was 4.2% at the start of 2026 and 4.4% in November 2026, and Kroll recommends 5.0%. I therefore take a moderate 5%, which is in line with these estimates and below the recent past.

### 3.3. Choosing portfolio weights

The optimization uses historical annualized means μ and covariance matrix Σ. The global minimum-variance portfolio (GMV) minimizes the portfolio variance. The tangency portfolio (TAN) maximizes the estimated Sharpe ratio:

$$\max_w\frac{w'\mu-r_f}{\sqrt{w'\Sigma w}}.$$

GMV uses only covariances. TAN seeks the most excess return per unit of volatility, so it also uses estimated means. The risk-free input is the relevant period's average historical T-bill rate. CAPM required returns (with the assumed premium) are not optimization inputs.

GMV\_long and TAN\_long require non-negative weights. GMV\_short and TAN\_short allow negative weights, representing short positions. GMV\_cap25 and TAN\_cap25 impose both non-negative weights and a maximum of 25% in any asset.

### 3.4. Sensitivity and changing conditions

The sensitivity checks ask whether small changes in the estimates lead to very different holdings. First, I raise and lower each asset's estimated mean by one standard error, leaving all other inputs fixed, and solve TAN\_long again. This connects uncertainty in the averages directly to uncertainty in the allocation.

Second, I move each pairwise correlation halfway and fully toward the average correlation, while keeping individual variances fixed. I solve GMV\_long and TAN\_long again to see how much their weights depend on those differences.

To examine changes over time, I split the data into H1, October 2016–September 2021, and H2, October 2021–September 2026. Each half contains 60 months. I compare asset statistics, betas and separately fitted portfolios across the two halves.

Finally, I use an exponentially weighted moving average (EWMA) approach with decay factor λ = 0.94. More recent months receive more weight when estimating means, covariances and the risk-free input. The decay factor of 0.94 is taken from the course material.[^course]

[^course]: University of Padova (2025), *Financial econometrics in Stata* (see References).

### 3.5. Out-of-sample test

The out-of-sample test asks whether weights chosen using earlier data perform well later. I estimate the optimized target weights using H1 only, then evaluate them on H2 returns. The target weights stay fixed through H2, and each month the portfolio is rebalanced back to them. EW is also rebalanced monthly. The EWMA version of the test follows the same procedure using H1 inputs. H2 Sharpe ratios use H2's average T-bill rate. As a simpler check over the full sample, I also compare EW with ACWI year by year.

### 3.6. Adjusting the investor's overall risk

Choosing a risky portfolio and deciding how much to invest in it are separate decisions. For a fraction x in EW and the rest in the risk-free asset, the one-period allocation relation is

$$E[R_C]=r_f+x(E[R_{EW}]-r_f),\qquad
\sigma_C=x\sigma_{EW},\quad 0\leq x\leq1.$$

Holding less EW reduces both volatility and expected excess return. These combinations lie on a capital allocation line (CAL) through EW.

## 4. Results

### 4.1. Historical performance and diversification

EW combined a 13.3% annualized mean with 13.2% volatility. Its volatility was below that of every individual stock and ACWI, whose volatility was 14.6%. EW's full-sample Sharpe ratio of 0.82 exceeded ACWI's 0.71 but remained below SPY's 0.85. Table A1 reports the complete descriptive statistics.

The means are imprecise. Microsoft's 95% interval extends from 11.4% to 40.2%, and EW's from 4.9% to 21.6%. These wide intervals matter because the optimization treats historical means as estimates of expected returns. The Treasury bond fund's annualized mean was 0.3%, below the T-bill average of 2.4%.

Correlations between the holdings were low. The average was 0.18 across all 21 pairs, 0.23 among the six stocks and 0.08 between the bond fund and the stocks. EW volatility was 0.58 of the average individual-asset volatility of 22.8%. If more assets with the same average covariance were added, equal-weight volatility would keep falling but never go below a floor of 10.3%. Across all equal-weight subsets, average volatility fell from 22.8% for single assets to 18.2% for pairs and 13.2% for all seven, and it first dropped below ACWI's 14.6% with five holdings. The six-stock equal-weight portfolio without the Treasury bond fund had volatility of 15.2%.

Equal capital shares produced unequal risk contributions. Intesa supplied 25.2% of EW standard deviation, while the Treasury bond fund supplied 1.2%. The bond fund reduced the volatility of the mix despite its weak return. Its relationship with stocks over time is examined in Section 4.4.

### 4.2. Market exposure and required returns

Table 1 places the regression estimates beside the three return measures. Intesa had the highest ACWI beta, and its interval lay entirely above one. Colgate had lower market sensitivity, consistent with its intended role. EW's beta of 0.71 equals the weighted average of the seven betas. The Treasury bond fund's full-sample beta was small but positive, with its interval excluding zero. Against SPY instead of ACWI, most betas changed little, but Intesa's fell from 1.33 to 1.06, so the measured exposure also depends on the market proxy.

**Table 1. CAPM estimates and distinct return concepts**

**Panel A. Monthly excess-return regressions, October 2016–September 2026**

| Series | β ACWI | 95% CI of β | Annual α (%) | p(α) | R² | Residual SD (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Microsoft | 0.93 | (0.71, 1.16) | 13.6 | 0.02 | 0.36 | 18.4 |
| Colgate | 0.53 | (0.33, 0.73) | −2.6 | 0.61 | 0.19 | 15.9 |
| Exxon Mobil | 0.83 | (0.50, 1.15) | 3.5 | 0.68 | 0.18 | 25.8 |
| Intesa | 1.33 | (1.01, 1.66) | 8.1 | 0.34 | 0.36 | 26.1 |
| Novo Nordisk | 0.62 | (0.26, 0.98) | 4.4 | 0.64 | 0.09 | 28.9 |
| Toyota | 0.64 | (0.40, 0.88) | 0.1 | 0.99 | 0.19 | 19.2 |
| Treasury bond fund | 0.11 | (0.02, 0.19) | −3.2 | 0.13 | 0.05 | 6.4 |
| EW | 0.71 | (0.61, 0.81) | 3.4 | 0.20 | 0.62 | 8.2 |

**Panel B. Historical means, fitted CAPM returns and CAPM required returns**

| Series | Historical mean (%) | In-sample CAPM (%) | CAPM required (%) |
| --- | ---: | ---: | ---: |
| Microsoft | 25.8 | 12.2 | 9.7 |
| Colgate | 5.3 | 8.0 | 7.6 |
| Exxon Mobil | 14.5 | 11.0 | 9.1 |
| Intesa | 24.4 | 16.3 | 11.7 |
| Novo Nordisk | 13.3 | 8.8 | 8.1 |
| Toyota | 9.1 | 9.1 | 8.2 |
| Treasury bond fund | 0.3 | 3.5 | 5.5 |
| EW | 13.3 | 9.8 | 8.5 |

*Note:* 120 monthly USD excess-return observations, with an intercept. Alpha and residual SD are annualized; beta, intervals, p-values and R² are dimensionless. Common historical inputs: E\[Rm\] = 12.9%, rf = 2.4% and market premium 10.4%. Required-return inputs: September 2026 GS10 of 4.99% and the 5.0% premium applied to ACWI betas in Section 3.2, so the implied forward E\[Rm\] is 10.0%. Calculations use unrounded inputs, so displayed historical means may differ slightly from displayed CAPM returns plus alpha. *Source:* Yahoo Finance and FRED.

Novo Nordisk illustrates why total volatility and market exposure should be separated. Its regression R² was 0.09 and its residual volatility was 28.9% per year. Much of its variation was outside the fitted market relationship. That is why its required return of 8.1% is below Exxon Mobil's 9.1%, even though Novo Nordisk was the more volatile stock. Under the CAPM, investors are paid only for market risk, because they can reduce firm-specific risk by diversifying. EW's R² was 0.62, compared with an individual-asset average of 0.20, and its residual volatility was 8.2%. Combining holdings reduced firm-specific risk, but some unexplained risk remained.

Microsoft is the only asset whose alpha was significant at the 5% level. Over this decade it earned well above what its beta alone would explain.

### 4.3. Full-sample optimized portfolios

Table 2 separates the full-sample fit from H1 weights evaluated in H2. GMV\_long allocated 88.0% to the Treasury bond fund and achieved fitted volatility of 6.0%. Its estimated return was below the risk-free rate, giving a negative Sharpe ratio. Under these inputs, T-bills offered both a higher return and lower risk. The 25% cap forced the minimum-variance portfolio to spread across six assets, with only 25% in the bond fund. Its volatility of 10.6% was below EW's, but so was its Sharpe ratio of 0.66.

**Table 2. Portfolio weights and annualized performance in USD**

**Panel A. Full-sample weights and fitted performance, October 2016–September 2026**

| Portfolio | MSFT | CL | XOM | ISP | NVO | TM | IEF | Mean | SD | Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EW | 14.3 | 14.3 | 14.3 | 14.3 | 14.3 | 14.3 | 14.3 | 13.3 | 13.2 | 0.82 |
| GMV\_long | 0.3 | 0.0 | 7.7 | 0.0 | 0.0 | 4.0 | 88.0 | 1.8 | 6.0 | −0.10 |
| TAN\_long | 66.0 | 0.0 | 10.0 | 19.5 | 4.5 | 0.0 | 0.0 | 23.8 | 18.9 | 1.13 |
| GMV\_short | 0.5 | −1.1 | 8.1 | −0.4 | −0.4 | 4.3 | 89.1 | 1.8 | 6.0 | −0.11 |
| TAN\_short | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| GMV\_cap25 | 15.2 | 25.0 | 10.6 | 0.0 | 7.0 | 17.2 | 25.0 | 9.4 | 10.6 | 0.66 |
| TAN\_cap25 | 25.0 | 0.0 | 14.5 | 24.6 | 14.3 | 4.0 | 17.6 | 16.9 | 15.0 | 0.97 |

**Panel B. H1 target weights and H2 realized performance**\
H1: October 2016–September 2021. H2: October 2021–September 2026.

| Portfolio | MSFT | CL | XOM | ISP | NVO | TM | IEF | H2 mean | H2 SD | H2 Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EW | 14.3 | 14.3 | 14.3 | 14.3 | 14.3 | 14.3 | 14.3 | 13.1 | 13.8 | 0.68 |
| GMV\_long | 0.0 | 0.0 | 6.5 | 0.8 | 0.0 | 10.2 | 82.5 | 1.2 | 7.8 | −0.34 |
| TAN\_long | 49.9 | 0.0 | 0.0 | 0.0 | 1.5 | 7.7 | 41.0 | 8.0 | 15.7 | 0.27 |
| TAN\_cap25 | 25.0 | 0.0 | 0.0 | 0.8 | 24.2 | 25.0 | 25.0 | 6.6 | 15.8 | 0.18 |
| ACWI | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 12.1 | 14.9 | 0.56 |

*Note:* Weights, means and SDs are percentages; Sharpe ratios are dimensionless. Panel A estimates and evaluates weights on all 120 months. Panel B estimates targets in H1 and restores them monthly through H2 without re-estimation; each half has 60 months. Risk-free averages: full sample 2.4%, H1 1.1%, H2 3.8%. Costs and taxes are excluded. Rounded weights may not sum to 100%. TAN\_short has no finite solution. n/a means not applicable. *Source:* Yahoo Finance and FRED; author's calculations.

TAN\_long concentrated 66.0% in Microsoft, with fitted Sharpe 1.13. The capped version spread capital more widely, with Sharpe 0.97. Both beat EW in-sample. This is expected, since EW itself meets their constraints and the optimizer could have chosen it. Microsoft's share of TAN\_long standard deviation was 72.0%, showing its risk concentration. TAN\_long bought Microsoft, Intesa, Exxon Mobil and Novo Nordisk, the four assets with clearly positive alphas, which lay above the security market line (the CAPM relation between beta and required return). It gave nothing to Colgate and the bond fund, whose alphas were negative.

With short sales allowed, there is no finite maximum-Sharpe portfolio for these inputs. The reason lies in the bond fund. The unrestricted minimum-variance portfolio is about 89% bond fund, and that fund earned less than T-bills, so its expected return of 1.76% is below the risk-free rate of 2.43%. As a result, ever larger long and short positions keep raising the Sharpe ratio toward a limit that no finite portfolio reaches. This is why TAN\_short has no weights in Table 2. TAN\_long still exists because its non-negative weights are bounded.

### 4.4. Sensitivity and changing conditions

The estimated TAN\_long weights responded strongly to the mean shocks. In 9 of the 14 cases, some weight moved by more than 10 percentage points. Reducing Intesa's mean by one standard error removed its 19.5% holding. The correlation adjustments had a smaller effect, moving TAN\_long weights by at most 3.4 percentage points. Thus, within the changes tested, the allocation was much more sensitive to the uncertain means than to differences between pairwise correlations.

GMV was unaffected by mean shocks because its objective does not use means. Correlation shrinkage changed GMV\_long weights by at most 7.7 percentage points, while leaving it heavily invested in the Treasury bond fund.

The asset means changed sharply between the halves. Microsoft's annualized mean fell from 35.2% in H1 to 16.4% in H2, while Exxon Mobil's rose from 1.6% to 27.5%. The separate sub-period fits also produced different allocations. H1 TAN\_long held 49.9% in Microsoft and 41.0% in the Treasury bond fund. Fitting the same method to H2 instead gave 18.0% in Microsoft, 41.4% in Exxon Mobil and 40.6% in Intesa.

Market relationships changed too. The Treasury bond fund's beta moved from −0.12 in H1 to 0.32 in H2. Exxon Mobil's beta intervals also did not overlap across the halves. The Treasury bond fund's correlation with ACWI changed from −0.33 in H1 to 0.62 in H2. The change came in 2022, and the correlation stayed positive afterwards.

### 4.5. Out-of-sample test

EW held up best by H2 Sharpe ratio. Table 2, Panel B reports 0.68 for EW, followed by 0.56 for ACWI, 0.27 for TAN\_long, 0.18 for TAN\_cap25 and −0.34 for GMV\_long. Calendar years give a less favorable picture. EW beat ACWI in only 4 of the 11 calendar years and lagged it in 2024, 2025 and January–September 2026. This is one five-year test, and I settled the asset list after seeing early results, which weakens it as an independent check. The gaps are untested, so the ranking describes this period only.

The H1 TAN\_long allocation entered H2 with a large Treasury bond fund holding and no Exxon Mobil or Intesa, the assets with the highest H2 means. The bond fund then underperformed T-bills.

With EWMA inputs, the long-only tangency portfolio did slightly better in the later period while the capped version did slightly worse. Both stayed well below EW. Giving recent observations more weight therefore left EW as the preferred risky portfolio.

### 4.6. Adjusting overall risk

The capital allocation line through EW shows the trade-off between risk and expected return that the investor can choose along. With historical inputs, for example, half in EW and half in T-bills would have given a mean of 7.8% and volatility of 6.6%, with the same Sharpe ratio of 0.82 as EW alone. Moving along the line changes the amount of risk, not the reward per unit of risk.

## 5. Discussion and limitations

The seven assets diversified well because their returns moved together only weakly. Combining them reduced firm-specific risk and left EW with less market risk than ACWI. Not every asset played its intended role, though. Colgate was the least and Intesa the most market-sensitive stock, as expected, but the bond fund lost its diversifying role after 2022, and Intesa carried a quarter of EW's risk with only one-seventh of the money.

Optimization raised the fitted Sharpe ratio, but the gain rests on the estimated means. TAN\_long put two-thirds of the money in Microsoft, whose historical mean was high but very uncertain. Only Microsoft's alpha was significant, so the weights of the other holdings rest on differences that may be due to chance. Changes in the means well inside their confidence intervals were enough to reshuffle the weights, and the portfolio fitted on the first half did poorly in the second. The weights look precise, but the inputs behind them are rough estimates.

The 25% cap limits concentration, but the weights still rest on the same uncertain means. TAN\_cap25 also did worse than TAN\_long in the later period. The minimum-variance portfolio avoids the means altogether, yet it ended up almost entirely in the bond fund, which did worse than simply holding T-bills.

I keep EW because its weights need no forecast of which asset will do best, and the sensitivity checks showed that these forecasts are the optimizer's weak point. EW also held up best in the later-period test. The choice has real costs. In the full sample the optimized portfolios had higher fitted Sharpe ratios, EW had a lower Sharpe ratio than SPY, and it did worse than ACWI in recent years. For planning, a reasonable expected return for EW is its CAPM required return of 8.5%, not its historical 13.3%.

The bond fund lowered full-sample volatility, but its value as a diversifier depends on how bonds and stocks move together, and that changed after 2022. In H1 its negative beta made it work like insurance against market falls, the kind of asset the CAPM says investors accept at a low return. In H2 it lost that role while its return stayed low. The weak later-period results of the optimized portfolios fit both estimation error and this change in stock–bond behavior, and the data cannot separate the two.

The study takes a dollar perspective, so Intesa's returns include the euro–dollar exchange rate. Measured in euros, its volatility was 29.7% rather than 32.5%, and a rough euro-based beta was about 1.11 rather than 1.33. Timing is a smaller issue. Milan closes before New York, and on a few month-ends the trading calendars end on different days.

CAPM depends on the chosen proxy and a single market factor. ACWI covers global equities only, so it leaves out government bonds and the other assets of the theoretical market portfolio. This matters most for the bond fund's beta and required return.

## 6. Conclusion

The seven-asset portfolio combines different economic exposures and diversified well. Equal weights gave a volatility of 13.2%, below every single stock and ACWI, and a market beta of 0.71, with a required return of 8.5%. Optimization raised the fitted Sharpe ratio, but the optimized weights moved with small changes in the estimated means and did worse than EW in the later period, so they give no good reason to leave equal weights. I keep one-seventh in each asset as the risky portfolio and accept its lower fitted Sharpe ratio. The investor can then set the overall level of risk by mixing EW with T-bills along the capital allocation line, with the share in EW depending on their own risk preference.

## References and tools

Berk, J. and DeMarzo, P. (2024). *Corporate Finance*, 6th edition. Pearson. Chapters 10–11, as used in the course lecture slides.

Damodaran, A. (2026). Implied equity risk premium, NYU Stern. [Historical table](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histimpl.html) (4.23% for the start of 2026) and [current estimate](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm) (4.41% on 1 November 2026). Retrieved on 5 November 2026.

Federal Reserve Bank of St. Louis (2026). FRED series [TB3MS](https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS), three-month Treasury bill rate, and [GS10](https://fred.stlouisfed.org/graph/fredgraph.csv?id=GS10), ten-year Treasury constant maturity rate. Monthly observations, downloaded on 30 October 2026.

Kroll (2026). [Recommended U.S. equity risk premium and corresponding risk-free rates](https://www.kroll.com/en/reports/cost-of-capital/recommended-us-equity-risk-premium-and-corresponding-risk-free-rates). Recommended U.S. premium of 5.0%, reaffirmed in the January 2026 cost of capital update. Retrieved on 5 November 2026.

University of Padova (2025). *Financial econometrics in Stata*. Lecture slides and Stata do-file, Risk and Portfolio Management, Module A, course 2025–2026. The material uses an exponentially weighted moving average (EWMA) with decay factor λ = 0.94 for the mean and covariance estimates of the optimized portfolios.

Yahoo Finance (2026). Adjusted historical prices, dividends and exchange rates for MSFT, CL, XOM, ISP.MI, NVO, TM, IEF, ACWI, SPY and EURUSD=X. Retrieved through yfinance and downloaded on 30 October 2026. Provider: [Yahoo Finance](https://finance.yahoo.com/).

*Tools note:* The analysis was done in Python with NumPy, pandas, SciPy, statsmodels, Matplotlib and yfinance. The data, code and a README with replication steps are in the accompanying file Abolahrari\_Omid\_RPM\_2025.zip.

## Appendix A. Descriptive evidence

**Table A1. Historical descriptive statistics in USD, October 2016–September 2026**

| Series | Mean (%) | SD (%) | 95% CI of mean (%) | Sharpe | Worst month (%) | Best month (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Microsoft | 25.8 | 22.8 | (11.4, 40.2) | 1.03 | −17.2 | 24.6 |
| Colgate | 5.3 | 17.6 | (−5.8, 16.5) | 0.16 | −14.0 | 15.0 |
| Exxon Mobil | 14.5 | 28.4 | (−3.4, 32.5) | 0.43 | −26.2 | 26.9 |
| Intesa | 24.4 | 32.5 | (3.8, 45.0) | 0.67 | −32.1 | 39.0 |
| Novo Nordisk | 13.3 | 30.1 | (−5.8, 32.3) | 0.36 | −37.0 | 21.3 |
| Toyota | 9.1 | 21.2 | (−4.3, 22.6) | 0.32 | −15.0 | 20.5 |
| Treasury bond fund | 0.3 | 6.6 | (−3.9, 4.5) | −0.32 | −4.7 | 4.6 |
| EW | 13.3 | 13.2 | (4.9, 21.6) | 0.82 | −8.7 | 11.6 |
| ACWI | 12.9 | 14.6 | (3.6, 22.1) | 0.71 | −13.4 | 11.8 |
| SPY | 15.4 | 15.3 | (5.7, 25.1) | 0.85 | −12.5 | 12.7 |

*Note:* 120 monthly simple returns per series. Means, SDs and mean confidence intervals are annualized. Worst and best returns refer to individual months, not annual outcomes. Confidence intervals use mean ± 2 SE, with SE equal to annualized SD divided by √10. Sharpe ratios use the historical average T-bill rate of 2.4% and are dimensionless. *Source:* Yahoo Finance and FRED; author's calculations.
