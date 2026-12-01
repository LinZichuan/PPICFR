import os

import numpy as np

from utils import get_config_dict, load_data, sample_data


def evaluate_bin(yf, t, tau_true, tau_pred):
    tau_true = tau_true.flatten()
    tau_pred = tau_pred.flatten()
    pehe = np.sqrt(np.mean(np.square(tau_pred - tau_true)))

    ate_pred = np.mean(tau_pred)
    att_pred = np.mean(tau_pred[t > 0])
    att = np.mean(tau_true[t > 0])
    ate = np.mean(tau_true)

    bias_att = np.abs(att_pred - att)
    bias_ate = np.abs(ate_pred - ate)

    return {"E_pehe": pehe, "E_att": bias_att, "E_ate": bias_ate, "ate_pred": ate_pred, "ate_true": ate}


def save_eval_result(result_str, result_file):
    with open(result_file, 'a') as f:
        f.write('%s\n' % result_str)


def summarize_repetitions(values):
    """Return mean, sample standard deviation, and standard error."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("Cannot summarize an empty repetition series")
    mean = float(array.mean())
    sd = float(array.std(ddof=1)) if array.size > 1 else 0.0
    se = float(sd / np.sqrt(array.size)) if array.size > 1 else 0.0
    return mean, sd, se


def format_repetition_metric(name, values):
    mean, sd, se = summarize_repetitions(values)
    return "{}: mean={:.6f} sd={:.6f} se={:.6f}".format(name, mean, sd, se)


def evaluation(model_args):
    cfg = get_config_dict(model_args)
    if not cfg:
        print("No config files found:", model_args["config"])
        exit(1)
    use_y_scaler = bool(getattr(cfg, 'use_y_scaler', False))

    def effect_truth(split, name):
        if not use_y_scaler:
            return split['tau']
        if 'tau_original' not in split:
            raise RuntimeError(
                f"{name} split has no tau_original while use_y_scaler=true; "
                "refusing to mix normalized truth with original-scale predictions")
        return split['tau_original']

    print("log testing ...")
    print("cfg:{}".format(cfg))

    
    print("training dataset loading ...")
    data_train_path = cfg.data_path
    next_util_rate = cfg.next_util_rate
    feature_util_rate = cfg.feature_util_rate
    data_dict = load_data(data_train_path, feature_util_rate, next_util_rate)
    if use_y_scaler and (data_dict.get('tau_original') is data_dict.get('tau')
                         or 'y_scaler' not in data_dict):
        raise RuntimeError(
            "use_y_scaler=true requires a dataset with both tau_original and y_scaler; "
            "otherwise predictions and truth are on different scales")
    print("training dataset loading ...done.")

    eval_result_txt = "{}/eval_result.txt".format(cfg.pred_output_dir)
    eval_result_summary_txt = "{}/eval_result_summary.txt".format(cfg.pred_output_dir)
    if os.path.exists(eval_result_txt) and os.path.exists(eval_result_summary_txt):
        with open(eval_result_txt, 'r', errors='ignore') as f:
            existing = f.read(4096)
        required_markers = ("truth_scale=", "statistics=mean,sample_sd,standard_error")
        if not all(marker in existing for marker in required_markers):
            raise RuntimeError(
                "Existing eval_result.txt lacks required scale/statistics metadata. "
                "Remove eval_result.txt and eval_result_summary.txt to recompute the "
                "evaluation with matched scales and complete dispersion statistics.")
        print(f"Evaluation results already exist for model {cfg.model_name}, skipping evaluation.")
        return

    print("evaluation result loading ...")
    trainset_result = "{}/{}_train_result.test.npz".format(cfg.pred_output_dir, cfg.model_name)
    validset_result = "{}/{}_valid_result.test.npz".format(cfg.pred_output_dir, cfg.model_name)
    testset_result = "{}/{}_test_result.test.npz".format(cfg.pred_output_dir, cfg.model_name)
    if not os.path.exists(testset_result):
        print(f"Original test result file not found: {testset_result}")
    dict_train_result = np.load(trainset_result)
    dict_valid_result = np.load(validset_result)
    dict_test_result = np.load(testset_result)
    print("evaluation result loading ...done.")

    if "p_tau" in dict_test_result:
        for group, results in (("train", dict_train_result), ("valid", dict_valid_result),
                               ("test", dict_test_result)):
            actual = int(results["p_tau"].shape[1])
            if actual != cfg.n_experiments:
                raise RuntimeError(
                    "{} predictions contain {} repetitions, but n_experiments={}".format(
                        group, actual, cfg.n_experiments))

    test_eval_result = {"E_pehe": [], "E_att": [], "E_ate": [], "ate_pred": [], "ate_true": [], "key_loss": []}
    train_eval_result = {"E_pehe": [], "E_att": [], "E_ate": [], "ate_pred": [], "ate_true": [], "key_loss": []}
    valid_eval_result = {"E_pehe": [], "E_att": [], "E_ate": [], "ate_pred": [], "ate_true": [], "key_loss": []}

    for i_exp in range(cfg.n_experiments):
        '''split the dataset'''
        num_samples = cfg.num_samples
        train_data_dict, valid_data_dict, test_data_dict = sample_data(
                data_dict,
                train_ratio=cfg.train_rate,
                valid_ratio=cfg.val_rate,
                seed=i_exp,
                num_samples=num_samples,
                fix_testset=cfg.fix_testset
            )
        
        # if i_exp >= dict_test_result["p_tau"].shape[1]:
        #     break
        x_train = train_data_dict["x"]
        x_valid = valid_data_dict["x"]
        x_test = test_data_dict["x"]

        next_x_train = train_data_dict["next_x"]
        next_x_valid = valid_data_dict["next_x"]
        next_x_test = test_data_dict["next_x"]

        yf_train = train_data_dict["yf"]
        yf_valid = valid_data_dict["yf"]
        yf_test = test_data_dict["yf"]

        ycf_train = train_data_dict["ycf"]
        ycf_valid = valid_data_dict["ycf"]
        ycf_test = test_data_dict["ycf"]

        tau_train = effect_truth(train_data_dict, 'train')
        tau_valid = effect_truth(valid_data_dict, 'valid')
        tau_test = effect_truth(test_data_dict, 'test')

        t_train = train_data_dict["t"]
        t_valid = valid_data_dict["t"]
        t_test = test_data_dict["t"]

        if "p_tau" in dict_test_result:
            p_tau_test = dict_test_result["p_tau"][:, i_exp, -1]
            p_tau_train = dict_train_result["p_tau"][:, i_exp, -1]
            # p_tau = p_tau.squeeze()
            test_res = evaluate_bin(yf_test, t_test, tau_test, p_tau_test)
            train_res = evaluate_bin(yf_train, t_train, tau_train, p_tau_train)
            
            for k in test_res.keys():
                test_eval_result[k].append(test_res[k])
            for k in train_res.keys():
                train_eval_result[k].append(train_res[k])
        else:
            test_eval_result["ate_pred"] = dict_test_result["ate_pred"]
            test_eval_result["ate_true"] = dict_test_result["ate_true"]
            train_eval_result["ate_pred"] = dict_train_result["ate_pred"]
            train_eval_result["ate_true"] = dict_train_result["ate_true"]
            valid_eval_result["ate_pred"] = dict_valid_result["ate_pred"]
            valid_eval_result["ate_true"] = dict_valid_result["ate_true"]
    
    if "key_loss" in dict_test_result:
        test_eval_result["key_loss"] = dict_test_result["key_loss"]
        train_eval_result["key_loss"] = dict_train_result["key_loss"]
        valid_eval_result["key_loss"] = dict_valid_result["key_loss"]


    result_lines = [
        "truth_scale={} statistics=mean,sample_sd,standard_error runs={}".format(
            'original' if use_y_scaler else 'normalized', cfg.n_experiments),
        "----test set----",
    ]
    summary_parts = []

    if "p_ycf" in dict_test_result:
        for name, key in (("y_cf_var", "p_ycf"), ("y_f_var", "p_yf")):
            values = dict_test_result[key]
            variance = float(np.mean(np.var(values.reshape(-1, values.shape[1]), axis=1)))
            line = "{}: value={:.6f}".format(name, variance)
            result_lines.append(line)
            summary_parts.append(line)

    for name, values in test_eval_result.items():
        if name in ("ate_pred", "ate_true") or len(values) == 0:
            continue
        line = format_repetition_metric(name, values)
        result_lines.append(line)
        if name in ("E_pehe", "E_ate", "key_loss"):
            summary_parts.append(line)

    result_lines.append("----train set----")
    for name, values in train_eval_result.items():
        if name in ("ate_pred", "ate_true") or len(values) == 0:
            continue
        line = format_repetition_metric(name, values)
        result_lines.append(line)
        if name in ("E_pehe", "E_ate", "key_loss"):
            summary_parts.append(format_repetition_metric(name + "_in", values))

    ate_pred = np.asarray(test_eval_result["ate_pred"], dtype=float)
    ate_true = np.asarray(test_eval_result["ate_true"], dtype=float)
    if ate_pred.size == 0 or ate_true.size == 0:
        raise RuntimeError("Evaluation requires one ATE prediction and target per repetition")
    ate_mse_line = format_repetition_metric("ate_mse", np.square(ate_pred - ate_true))
    result_lines.append(ate_mse_line)
    summary_parts.append(ate_mse_line)

    diagnostics = {
        "ate_square_bias": float(np.square(np.mean(ate_pred - ate_true))),
        "ate_variance": float(np.mean(np.square(ate_pred - np.mean(ate_pred)))),
    }
    for name, value in diagnostics.items():
        line = "{}: value={:.6f}".format(name, value)
        result_lines.append(line)
        summary_parts.append(line)

    res = " ".join(summary_parts)
    print("res: ", res)
    save_eval_result("{} {}".format(cfg.model_name, "\n".join(result_lines)), eval_result_txt)
    save_eval_result("{} {}".format(cfg.model_name, res), eval_result_summary_txt)
    print("done.")
