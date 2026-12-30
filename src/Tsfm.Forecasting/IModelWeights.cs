namespace Tsfm.Forecasting;

/// <summary>
/// One network's pre-trained weights: <c>config.json</c> beside <c>model.safetensors</c>.
/// Streams, not paths: an embedded resource is located by the runtime rather than by
/// configuration.
/// </summary>
public interface IModelWeights
{
    /// <summary>Repository name and revision, for provenance.</summary>
    string Name { get; }

    /// <summary>The safetensors payload.</summary>
    Stream OpenModel();

    /// <summary>The published <c>config.json</c>, verbatim.</summary>
    string ModelConfigJson { get; }
}

/// <summary>Weights from a snapshot directory holding <c>config.json</c> and
/// <c>model.safetensors</c>, as published.</summary>
public sealed class DirectoryWeights : IModelWeights
{
    private readonly string _dir;

    /// <param name="dir">The snapshot directory.</param>
    /// <param name="name">Provenance label; defaults to the directory name.</param>
    /// <param name="howToFetch">Appended to the error when a file is missing, so the
    /// message says where the weights come from.</param>
    public DirectoryWeights(string dir, string? name = null, string? howToFetch = null)
    {
        _dir = dir;
        Name = name ?? Path.GetFileName(dir.TrimEnd(Path.DirectorySeparatorChar));
        foreach (var file in (string[])["config.json", "model.safetensors"])
            if (!File.Exists(Path.Combine(dir, file)))
                throw new FileNotFoundException(
                    $"{Path.Combine(dir, file)} not found. {howToFetch}".TrimEnd(), Path.Combine(dir, file));
    }

    public string Name { get; }

    public override string ToString() => Name;

    public Stream OpenModel() => File.OpenRead(Path.Combine(_dir, "model.safetensors"));

    public string ModelConfigJson => File.ReadAllText(Path.Combine(_dir, "config.json"));
}

/// <summary>Weights carried as embedded resources.</summary>
/// <param name="host">The assembly that carries them.</param>
/// <param name="name">Repository name and revision, for provenance.</param>
/// <param name="modelResource">Resource holding the safetensors payload.</param>
/// <param name="modelConfigResource">Resource holding <c>config.json</c>.</param>
public class EmbeddedWeights(System.Reflection.Assembly host, string name, string modelResource, string modelConfigResource)
    : IModelWeights
{
    public string Name => name;

    public override string ToString() => name;

    public Stream OpenModel() => Open(modelResource);

    public string ModelConfigJson
    {
        get
        {
            using var reader = new StreamReader(Open(modelConfigResource));
            return reader.ReadToEnd();
        }
    }

    private Stream Open(string resource)
        => host.GetManifestResourceStream(resource)
           ?? throw new InvalidOperationException(
               $"resource '{resource}' missing from {host.GetName().Name}; " +
               "the weights assembly was built without its payload");
}
