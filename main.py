# main.py
import argparse
from train import do_train, do_evaluate
from predict import do_predict
from eda import do_eda

def main():
    parser = argparse.ArgumentParser(description="Breast Cancer Diagnostic - Projekat (modularno)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Treniraj modele i sačuvaj najbolji")
    p_train.add_argument("--csv", required=True)
    p_train.add_argument("--out", default="OUT")
    p_train.add_argument("--test_size", type=float, default=0.2)
    p_train.add_argument("--select_topk", type=int, default=None)

    p_eval = sub.add_parser("evaluate", help="Učitaj postojeći model i evaluiraj")
    p_eval.add_argument("--csv", required=True)
    p_eval.add_argument("--out", default="OUT")
    p_eval.add_argument("--model", default=None)

    p_pred = sub.add_parser("predict", help="Predikcija za jedan uzorak (JSON)")
    p_pred.add_argument("--model", required=True)
    p_pred.add_argument("--row", required=True)

    p_eda = sub.add_parser("eda", help="Generiši EDA grafike i tabele")
    p_eda.add_argument("--csv", required=True)
    p_eda.add_argument("--out", default="OUT")

    args = parser.parse_args()

    if args.cmd == "train":
        do_train(args.csv, args.out, args.test_size, args.select_topk)
    elif args.cmd == "evaluate":
        do_evaluate(args.csv, args.out, args.model)
    elif args.cmd == "predict":
        do_predict(args.model, args.row)
    elif args.cmd == "eda":
        do_eda(args.csv, args.out)

if __name__ == "__main__":
    main()
