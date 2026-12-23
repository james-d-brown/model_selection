"""Entry point of the validation studies (Appendix G): python -m validation STUDY STEP [options].
Studies: small_scale_study (validation.small_scale_study); c11_difficulty (validation.c11.difficulty);
c11_comparators (validation.c11.comparators); fs_sizes (validation.synthetic.fs_sizes); c11_fs (validation.synthetic.fs_c11); c11_fs_score (validation.synthetic.fs_omission). The
container runs this module."""
import sys

STUDIES = {"small_scale_study": "validation.small_scale_study", "c11_difficulty": "validation.c11.difficulty",
           "c11_comparators": "validation.c11.comparators", "fs_sizes": "validation.synthetic.fs_sizes", "c11_fs": "validation.synthetic.fs_c11",
           "c11_fs_score": "validation.synthetic.fs_omission"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in STUDIES:
        print(__doc__)
        print("studies: " + ", ".join(STUDIES))
        raise SystemExit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2)
    import importlib
    importlib.import_module(STUDIES[sys.argv[1]]).main(sys.argv[2:])


if __name__ == "__main__":
    main()
