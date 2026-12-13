**Base comum aos três**

| Referência                                                                           | Uso                                                        |
| ------------------------------------------------------------------------------------ | ---------------------------------------------------------- |
| Rasmussen & Williams (2006), _Gaussian Processes for Machine Learning_               | GP, kernels, seleção de modelos                            |
| Titsias (2009), _Variational Learning of Inducing Variables in Sparse GPs_ (AISTATS) | pontos de indução                                          |
| Hensman, Fusi & Lawrence (2013), _Gaussian Processes for Big Data_ (UAI)             | ELBO por ponto, minibatches, verossimilhança não Gaussiana |
| Gardner et al. (2018), _GPyTorch_ (NeurIPS)                                          | implementação                                              |

**Modelo 1, GP Student-t**

| Referência                                                                                          | Uso                                                          |
| --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Mattos (2017), tese _Recurrent Gaussian Processes and Robust Dynamical Modeling_ (UFC), seção 4.1.1 | GP-tVB: Student-t com τ por ponto                            |
| Saul et al. (2016), _Chained Gaussian Processes_ (AISTATS)                                          | Student-t ignorando outliers                                 |
| Hensman, Fusi & Lawrence (2013), Gaussian Processes for Big Data (UAI)                              | SVGP: pontos de indução, q(u) explícito e ELBO com minibatch |

**Modelo 2, RGP-t**

| Referência                                                                                               | Uso                                                    |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Mattos et al. (2016), _Recurrent Gaussian Processes_ (ICLR)                                              | o RGP e o REVARB                                       |
| Mattos et al. (2017), _Deep Recurrent GPs for Outlier-Robust System Identification_ (J. Process Control) | o RGP-t (versão robusta)                               |
| Mattos & Barreto (2019), _A Stochastic Variational Framework for RGP Models_ (Neural Networks)           | S-REVARB: GRU de reconhecimento e minibatches          |
| Salimbeni & Deisenroth (2017), _Doubly Stochastic VI for Deep GPs_ (NeurIPS)                             | propagação por Monte Carlo e média linear na transição |

**Modelo 3, Bayesian GPLVM**

| Referência                                                                        | Uso                                             |
| --------------------------------------------------------------------------------- | ----------------------------------------------- |
| Tipping & Bishop (1999), _Probabilistic PCA_ (JRSS-B)                             | ponto de partida (PPCA)                         |
| Lawrence (2005), GPLVM (JMLR)                                                     | o GPLVM                                         |
| Titsias & Lawrence (2010), _Bayesian GPLVM_ (AISTATS)                             | a versão Bayesiana com ELBO                     |
| Lalchand, Ravuri & Lawrence (2022), _Generalised GPLVM with SVI_ (AISTATS)        | SVI e faltantes por máscara; é a base do código |
| Damianou, Titsias & Lawrence (2011), _Variational GP Dynamical Systems_ (NeurIPS) | extensão temporal (opcional)                    |
| Tutorial do GPyTorch, _GPLVM with SVI_                                            | implementação                                   |

**Avaliação**

| Referência                                | Uso                                  |
| ----------------------------------------- | ------------------------------------ |
| Gneiting & Raftery (2007) (JASA)          | interval score                       |
| Vovk, Gammerman & Shafer (2005)           | conformal prediction                 |
| Gibbs & Candès (2021) (NeurIPS)           | conformal adaptativo                 |
| Esquema da coleção `daily` da API da USGS | qualificadores e status de aprovação |

No forecast, a simulação livre do RGP está descrita em Mattos (2016 e 2019). Para o GP, basta Rasmussen & Williams.
