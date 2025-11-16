# Very small evaluator comparing predicted structured rules to ground truth
def compare_rules(pred, truth):
    # simple equality checks for keys
    keys = ['main_sign','arrows','time_ranges','duration_limit','exceptions']
    report = {}
    for k in keys:
        report[k] = (pred.get(k) == truth.get(k))
    return report
