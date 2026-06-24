import numpy as np
from numpy import random


def loss_distribution(lam, sigma, mu, banks, years, est_num=1000, sim_num=100000, seed=0):
    np.random.seed(seed)

    loss_sample = np.zeros((banks, years))

    for b in range(banks):
        for y in range(years):
            loss_sample[b][y] = random.poisson(lam=lam)

    sev_sample = [[0] * years for _ in range(banks)]

    for b in range(banks):
        for y in range(years):
            annual_losses = []

            for _ in range(int(loss_sample[b][y])):
                annual_losses.append(random.lognormal(mean=mu, sigma=sigma))

            sev_sample[b][y] = annual_losses

    lam_estimate = np.zeros(banks)

    for b in range(banks):
        lam_estimate[b] = np.mean(loss_sample[b])

    mu_estimate = np.zeros(banks)
    sig_estimate = np.zeros(banks)

    for b in range(banks):
        cur_sev = []

        for y in range(years):
            cur_sev += sev_sample[b][y]

        log_sev = np.log(cur_sev)
        mu_estimate[b] = np.mean(log_sev)
        sig_estimate[b] = np.std(log_sev)

    percent_estimate = np.zeros(banks)

    for b in range(banks):
        lam_sample = random.poisson(lam=lam_estimate[b], size=est_num)
        bank_loss = np.zeros(est_num)

        for i in range(est_num):
            cur_year_loss = 0

            for _ in range(int(lam_sample[i])):
                cur_year_loss += random.lognormal(
                    mean=mu_estimate[b],
                    sigma=sig_estimate[b]
                )

            bank_loss[i] = cur_year_loss

        percent_estimate[b] = np.percentile(bank_loss, 99.9)

    lam_true = random.poisson(lam=lam, size=sim_num)
    year_true = np.zeros(sim_num)

    for i in range(sim_num):
        if lam_true[i] == 0:
            year_true[i] = 0
        else:
            year_true[i] = np.sum(
                random.lognormal(mean=mu, sigma=sigma, size=lam_true[i])
            )

    true_percentile = np.percentile(year_true, 99.9)

    print(f"============ sigma = {sigma} lambda = {lam} ============")
    print(f"Estimate Mean: {np.mean(percent_estimate)}")
    print(f"Estimate St Deviation: {np.std(percent_estimate)}")
    print(f"Estimate Median: {np.median(percent_estimate)}")
    print(
        f"Estimate Coefficient of Variation: "
        f"{np.std(percent_estimate) / np.mean(percent_estimate)}"
    )
    print(f"True 99.9: {true_percentile}")


if __name__ == "__main__":
    loss_distribution(
        lam=10,
        sigma=1,
        mu=10,
        banks=100,
        years=10
    )