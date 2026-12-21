"""CP heuristics and repo exclusion. Positive/negative paths are real ones from the pilot samples."""

from __future__ import annotations

from tercel.data.filters import cf_problem_id_in_safim_window, cp_content_reasons, cp_path_reasons, repo_reason


def test_codeforces_paths():
    hits = [
        ("actium/cf", "0100/90/196a.cpp"),
        ("juarezpaulino/coderemite", "problemsets/Codeforces/C++/A260.cpp"),
        ("viing937/codeforces", "src/1535C.rs"),
        ("zubtsov/competitive-programming", "codeforces.com/1669F/solution.py"),
    ]
    for repo, path in hits:
        assert "cp_path_codeforces" in cp_path_reasons(repo, path), (repo, path)


def test_cloud_foundry_is_not_codeforces():
    for repo, path in [
        ("cloudfoundry-attic/cf-msbuild-tasks", "src/RestartAppTaskTest.cs"),
        ("Sherlock-Holo/cf-ddns", "src/ip.rs"),
        ("dcarley/cf-cli", "command/flag/locale.go"),
        ("cjkall/parking-system", "cf-chat/cf-chat-domain/src/main/java/com/cf/chat/domain/Message.java"),
    ]:
        assert cp_path_reasons(repo, path) == [], (repo, path)


def test_judges_vs_interview_vs_unrelated():
    assert "cp_path_judges" in cp_path_reasons("danzel-py/Kattis-Problem-Archive", "below2.1/busyschedule.cc")
    assert "cp_path_judges" in cp_path_reasons("RainChang/My_ACM_Exercises", "huawei/binarysearch/main.cpp")
    assert cp_path_reasons("Hellofafar/Leetcode", "Easy/558.java") == ["cp_path_interview"]
    assert cp_path_reasons("RC0D3/gramado", "landos/kernel/0mem/core/ps/pheap.c") == []
    assert cp_path_reasons("minecode/code_contest_frontend", "src/components/Authentication/Authentication.ts") == []
    assert cp_path_reasons("acme/acme-client", "src/acme.py") == []


def test_problem_id_and_safim_window():
    assert "cp_path_problem_id" in cp_path_reasons("x/y", "solutions/1700B.py")
    assert "cp_path_problem_id" in cp_path_reasons("zubtsov/competitive-programming", "codeforces.com/1669F/solution.py")
    assert cf_problem_id_in_safim_window("zubtsov/competitive-programming", "codeforces.com/1669F/solution.py")
    assert not cf_problem_id_in_safim_window("viing937/codeforces", "src/1535C.rs")  # contest 1535 is 2021
    assert not cf_problem_id_in_safim_window("x/svc", "v1700a/main.go")  # no Codeforces signal


def test_content_templates():
    cpp = "#include <bits/stdc++.h>\nusing namespace std;\nint main(){int t;cin>>t;while(t--){}}\n"
    assert "cp_tmpl_cpp_fastio" in cp_content_reasons("cpp", cpp)
    py = "n = int(input())\na = list(map(int, input().split()))\nprint(sum(a))\n"
    assert "cp_tmpl_py_stdin" in cp_content_reasons("python", py)
    lib = "import argparse\n\ndef main():\n    p = argparse.ArgumentParser()\n    print(p.parse_args())\n"
    assert cp_content_reasons("python", lib) == []
    assert cp_content_reasons("python", "# see https://codeforces.com/contest/1700/problem/B\n") == ["cp_text_codeforces"]


def test_repo_exclusion():
    tag = {"owner:nikolaasbender": "x_nick_owner", "base:quillwort": "x_ownrepo_name", "2dust/v2rayn": "x_realfim_repo"}
    args = ({"nikolaasbender"}, {"2dust/v2rayn"}, {"quillwort"}, tag)
    assert repo_reason(["NikolaasBender/anything", None, None], *args) == "x_nick_owner"
    assert repo_reason(["someone/quillwort", None, None], *args) == "x_ownrepo_name"
    assert repo_reason([None, "2dust/v2rayN", None], *args) == "x_realfim_repo"
    assert repo_reason(["a/b", "c/d", None], *args) is None
