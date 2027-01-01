from .launch import main


if __name__ == '__main__':
    from .utils.portable_models import check_offline_socket, is_portable

    if is_portable():
        import sys
        sys.addaudithook(check_offline_socket)
    raise SystemExit(main())
