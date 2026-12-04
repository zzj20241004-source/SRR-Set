"""Original elementwise KL(Beta(p)||Beta(q))."""
import torch

def beta_kl(alpha_p, beta_p, alpha_q, beta_q):
    """Elementwise KL(Beta(p)||Beta(q)); no dimension reduction."""
    log_norm_p = torch.lgamma(alpha_p) + torch.lgamma(beta_p) - torch.lgamma(
        alpha_p + beta_p)
    log_norm_q = torch.lgamma(alpha_q) + torch.lgamma(beta_q) - torch.lgamma(
        alpha_q + beta_q)
    return (
        log_norm_q - log_norm_p
        + (alpha_p - alpha_q) * (
            torch.digamma(alpha_p) - torch.digamma(alpha_p + beta_p))
        + (beta_p - beta_q) * (
            torch.digamma(beta_p) - torch.digamma(alpha_p + beta_p))
    )
