import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()  # helper processes of the packaged app start here and go no further
    from flyover.app.__main__ import main

    main()
