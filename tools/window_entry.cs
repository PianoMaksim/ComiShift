using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class ComiShift
{
    // .NET Framework exposes a single command line. Quote each argv element
    // using Windows' rules for runs of backslashes before a quote or the end.
    private static string Quote(string value)
    {
        var result = new StringBuilder("\"");
        int slashes = 0;
        foreach (char c in value)
        {
            if (c == '\\')
            {
                slashes++;
                continue;
            }
            if (c == '"')
            {
                result.Append('\\', slashes * 2 + 1);
            }
            else
            {
                result.Append('\\', slashes);
            }
            result.Append(c);
            slashes = 0;
        }
        return result.Append('\\', slashes * 2).Append('"').ToString();
    }

    [STAThread]
    public static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, @"app\ballontrans_pylibs_win\pythonw.exe");
        string launcher = Path.Combine(root, @"tools\gui.py");
        try
        {
            if (!File.Exists(python) || !File.Exists(launcher))
                throw new FileNotFoundException("请将启动程序和 app、tools 文件夹放在同一个目录里。");

            bool edit = args.Length > 0 && args[0] == "--editor";
            var command = new List<string> { "-X", "utf8", launcher, edit ? "gui-editor" : "gui" };
            for (int i = edit ? 1 : 0; i < args.Length; ++i)
                command.Add(args[i]);

            var start = new ProcessStartInfo(python, String.Join(" ", command.ConvertAll(Quote)))
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                WorkingDirectory = Environment.CurrentDirectory
            };
            using (Process child = Process.Start(start))
            {
                child.WaitForExit();
                if (child.ExitCode != 0)
                    throw new InvalidOperationException("图形程序意外退出。可查看软件目录里的 logs 文件夹。\n\n退出代码 " + child.ExitCode);
            }
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "ComiShift", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
