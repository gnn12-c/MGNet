from torch.optim import AdamW
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR, PolynomialLR
from torch.optim.lr_scheduler import LambdaLR

def build_adamw(model, lr, weight_decay):
    return AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def build_warmup_cosine_scheduler(optimizer, max_epochs, warmup_epochs, lr):
    scheduler_warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    scheduler_cosine = CosineAnnealingLR(
        optimizer,
        T_max=(max_epochs - warmup_epochs),
        eta_min=lr * 0.05,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[scheduler_warmup, scheduler_cosine],
        milestones=[warmup_epochs],
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
        },
    }


def build_warmup_hold_cosine_scheduler(optimizer, max_epochs, warmup_epochs, hold_epochs, lr):
    scheduler_warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    scheduler_constant = ConstantLR(
        optimizer,
        factor=1.0,
        total_iters=hold_epochs,
    )
    scheduler_cosine = CosineAnnealingLR(
        optimizer,
        T_max=(max_epochs - warmup_epochs - hold_epochs),
        eta_min=lr * 0.05,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[scheduler_warmup, scheduler_constant, scheduler_cosine],
        milestones=[warmup_epochs, warmup_epochs + hold_epochs],
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
        },
    }


def build_warmup_poly_scheduler(optimizer, max_epochs, warmup_epochs, power=1.0):
    scheduler_warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    scheduler_poly = PolynomialLR(
        optimizer,
        total_iters=(max_epochs - warmup_epochs),
        power=power,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[scheduler_warmup, scheduler_poly],
        milestones=[warmup_epochs],
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
        },
    }



def build_warmup_poly_with_min_lr_scheduler(optimizer, max_epochs, warmup_epochs, lr, power=1.0):
    scheduler_warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    eta_min_ratio = 0.05
    decay_iters = max_epochs - warmup_epochs
    def poly_decay_fn(current_step):
        decay_factor = (1.0 - current_step / decay_iters) ** power
        return (1.0 - eta_min_ratio) * decay_factor + eta_min_ratio
    scheduler_poly = LambdaLR(optimizer, lr_lambda=poly_decay_fn)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[scheduler_warmup, scheduler_poly],
        milestones=[warmup_epochs],
    )

    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
    }